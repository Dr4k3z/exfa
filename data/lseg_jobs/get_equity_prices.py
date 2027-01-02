from __future__ import annotations

import asyncio
from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date as Date
from datetime import timedelta as TimeDelta
from itertools import batched
from math import ceil
from uuid import UUID

import polars as pl
from pydantic import ValidationError

from exfa.config import TradingCalendar, tables_registry
from exfa.data_model import EquityPrice, equity_price_to_dataframe
from exfa.provider import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.utils import get_last_trading_day, logger


@dataclass
class PriceStats:
    upserted: int = 0
    failed_batches: int = 0
    failed_requests: int = 0
    empty_requests: int = 0
    invalid: int = 0
    rejected: int = 0


def load_product_ids(
    provider: PostgresProvider[pl.DataFrame], product_names: str | Sequence[str] | None
) -> dict[str, UUID]:
    product_ids = provider.find_products(product_names)
    products = provider.get_products(product_ids, columns=["underlying_ric", "product_id"])
    return {
        ric.strip(): UUID(product_id)
        for ric, product_id in products.iter_rows()
        if ric and ric.strip()
    }


async def fetch_historical_prices(
    provider: LsegDataProvider[pl.DataFrame],
    product_ids: dict[str, UUID],
    start_date: Date,
    end_date: Date,
    stats: PriceStats,
) -> list[EquityPrice]:
    """
    Fetch one batch concurrently, keeping successful products if a sibling request fails.
    """

    fields = EquityPrice.lseg_fields()
    # Some listings omit the first day when the request starts on that session.
    request_start = start_date - TimeDelta(days=1) if start_date > Date.min else start_date
    requests = (
        provider.request_historical_payloads_async([ric], request_start, end_date, fields)
        for ric in product_ids
    )
    results = await asyncio.gather(*requests, return_exceptions=True)
    observations: list[EquityPrice] = []
    for ric, result in zip(product_ids, results, strict=True):
        if isinstance(result, Exception):
            stats.failed_requests += 1
            logger.error(f"{ric} | price request failed | {type(result).__name__}: {result}")
            continue
        if isinstance(result, BaseException):
            raise result
        if not result:
            stats.empty_requests += 1
            logger.warning(f"{ric} | no prices returned")
            continue
        if len(result) != 1 or result[0].ric != ric:
            stats.failed_requests += 1
            logger.error(
                f"{ric} | unexpected price response | {[item.ric for item in result]}"
            )
            continue

        before = len(observations)
        for record in result[0].iter_records():
            try:
                price = EquityPrice.model_validate({**record, "product_id": product_ids[ric]})
            except ValidationError as error:
                stats.invalid += 1
                logger.debug(f"{ric} | invalid price | {error}")
                continue
            if start_date <= price.date <= end_date:
                observations.append(price)
        if len(observations) == before:
            stats.empty_requests += 1
            logger.warning(f"{ric} | no valid prices in the requested interval")
    return observations


async def process_equity_prices(
    postgres: PostgresProvider[pl.DataFrame],
    provider: LsegDataProvider[pl.DataFrame],
    product_ids: dict[str, UUID],
    start_date: Date,
    end_date: Date,
    batch_size: int,
) -> PriceStats:
    """
    Commit each batch independently before moving on to the next group of RICs.
    """

    if batch_size < 1 or end_date < start_date:
        raise ValueError("Expected a positive batch size and an ordered date range")
    stats = PriceStats()
    total = ceil(len(product_ids) / batch_size)
    for index, batch in enumerate(batched(product_ids.items(), batch_size, strict=False), 1):
        products = dict(batch)
        label = f"[{index}/{total}] {len(products)} RICs"
        logger.info(f"{label} | fetching {start_date} to {end_date}")
        try:
            prices = await fetch_historical_prices(
                provider, products, start_date, end_date, stats
            )
            if not prices:
                logger.warning(f"{label} | no valid prices to write")
                continue
            result = postgres.bulk_upsert_dataframe(
                tables_registry.LSEG_EquityPrices_Table,
                equity_price_to_dataframe(prices),
                conflict_columns=("date", "product_id"),
            )
        except Exception as error:  # noqa: BLE001 - keep independent batches running
            stats.failed_batches += 1
            logger.error(
                f"{label} | batch failed for {', '.join(products)} | {type(error).__name__}: {error}"
            )
            continue

        stats.upserted += result.inserted
        stats.rejected += len(result.rejected_rows)
        for row in result.rejected_rows:
            price = prices[row.position]
            logger.error(f"Rejected {price.product_id} {price.date} | {row.reason}")
        logger.info(
            f"{label} | {result.inserted:,} upserted, {len(result.rejected_rows)} rejected"
        )

    logger.info(
        f"{total} batches | {stats.upserted:,} prices upserted, {stats.failed_batches} failed batches, "
        f"{stats.failed_requests} failed requests, {stats.empty_requests} empty responses, "
        f"{stats.invalid} invalid prices, {stats.rejected} database rejections"
    )
    return stats


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description="Upsert daily LSEG equity prices in independent batches."
    )
    parser.add_argument(
        "--products", "--product", nargs="+", help="Exact catalog product names"
    )
    parser.add_argument("--start-date", type=Date.fromisoformat)
    parser.add_argument("--end-date", type=Date.fromisoformat)
    parser.add_argument(
        "--batch-size", type=int, default=25, help="Products per upsert (default: 25)"
    )
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--requests-per-second", type=float, default=4)
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_concurrency < 1 or args.max_retries < 0:
        parser.error("Batch size and concurrency must be positive and retries nonnegative")
    if not 0 < args.requests_per_second < float("inf"):
        parser.error("Request rate must be finite and positive")
    args.start_date = args.start_date or get_last_trading_day(TradingCalendar.NASDAQ, n_last=2)
    args.end_date = args.end_date or get_last_trading_day(TradingCalendar.NASDAQ)
    if args.end_date < args.start_date:
        parser.error("End date must be on or after start date")
    return args


async def main() -> None:
    args = parse_args()
    with PostgresProvider(adapter=PolarsAdapter()) as postgres:
        product_ids = load_product_ids(postgres, args.products)
        if not product_ids:
            logger.warning("No matching products with an underlying RIC")
            return
        async with LsegDataProvider(
            adapter=PolarsAdapter(),
            max_concurrency=args.max_concurrency,
            requests_per_second=args.requests_per_second,
            max_retries=args.max_retries,
        ) as provider:
            await process_equity_prices(
                postgres,
                provider,
                product_ids,
                args.start_date,
                args.end_date,
                args.batch_size,
            )


if __name__ == "__main__":
    asyncio.run(main())
