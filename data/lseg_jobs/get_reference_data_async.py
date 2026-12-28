from __future__ import annotations

import asyncio
from argparse import ArgumentParser, Namespace
from datetime import date as Date
from itertools import batched
from time import perf_counter
from typing import cast
from uuid import UUID

import polars as pl
from pydantic import ValidationError

from exfa.config import TradingCalendar, tables_registry
from exfa.data_model import RefData, ref_data_to_dataframe
from exfa.provider import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.utils.dates import get_last_trading_day
from exfa.utils.logger import logger

DEFAULT_BATCH_SIZE = 100
MAX_PRODUCTS = 4  # products in progress (bounds database connections)
MAX_LSEG_CALLS = 2  # batch requests in flight


def str_column(frame: pl.DataFrame, name: str) -> list[str]:
    column = frame.get_column(name)
    if column.dtype != pl.String:
        raise TypeError(f"{name}: expected `str`, got {column.dtype}")
    return cast(list[str], column.drop_nulls().to_list())


def get_usd_product_names(postgres_provider: PostgresProvider[pl.DataFrame]) -> list[str]:
    products = postgres_provider.get_products()
    usd = products.filter(pl.col("underlying_currency") == "US Dollar")
    return list(dict.fromkeys(str_column(usd, "name")))


def load_product_names() -> list[str]:
    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        return get_usd_product_names(provider)


def load_instrument_ids(
    product_name: str, maturity_date: Date | None = None
) -> dict[str, UUID]:
    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        product_ids = provider.find_products(product_name)
        maturity_ids = provider.find_maturities(
            product_ids, min_maturity_date=maturity_date, max_maturity_date=maturity_date
        )
        instruments = provider.get_instruments(maturity_ids=maturity_ids)

    contracts = instruments.filter(pl.col("lseg_ric").is_not_null())
    result: dict[str, UUID] = {}
    for ric, instrument_id in contracts.select("lseg_ric", "instrument_id").iter_rows():
        result[ric] = UUID(str(instrument_id))

    return result


def write_ref_data_to_postgres(df: pl.DataFrame) -> int:
    table = tables_registry.OptionReferenceData_Table
    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        result = provider.insert_dataframe_into_table(
            table,
            df,
            drop_unknown_columns=False,
            conflict_columns=("instrument_id", "date"),
            preserve_null_columns=df.columns,
        )
    logger.info(
        f"Upserted {result.inserted:,} observations "
        f"in {table.qualified_name}. "
        f"{len(result.rejected_rows):,} have been rejected."
    )
    return result.inserted


def parse_observations(
    payloads, instrument_ids: dict[str, UUID], start_date: Date, end_date: Date
) -> list[RefData]:
    observations: list[RefData] = []
    rejected = 0

    for payload in payloads:
        instrument_id = instrument_ids[payload.ric]

        for record in payload.iter_records():
            try:
                observation = RefData.model_validate(
                    {**record, "instrument_id": instrument_id}
                )
            except ValidationError as error:
                rejected += 1
                logger.debug(f"Invalid observation for {payload.ric}: {error}")
                continue
            if observation.implied_volatility is None:
                rejected += 1
                continue

            if start_date <= observation.date <= end_date:
                observations.append(observation)

    logger.info(
        f"Retrieved {len(observations):,} valid observations "
        f"for {len(instrument_ids):,} requested instruments. "
        f"Rejected {rejected:,} observations."
    )
    return observations


async def process_product(
    provider: LsegDataProvider,
    product_name: str,
    maturity_date: Date | None,
    start_date: Date,
    end_date: Date,
    batch_size: int,
) -> int:
    instrument_ids = await asyncio.to_thread(load_instrument_ids, product_name, maturity_date)
    if not instrument_ids:
        logger.warning(f"{product_name}: no instruments found")
        return 0

    num_batches = (len(instrument_ids) + batch_size - 1) // batch_size
    batches = enumerate(batched(instrument_ids.items(), batch_size, strict=False), start=1)
    saved = 0

    for batch_id, batch in batches:
        label = f"{product_name} batch {batch_id}/{num_batches}"
        batch_ids = dict(batch)
        logger.info(f"Processing {label} ({len(batch_ids)} instruments)")

        payloads = await provider.request_historical_payloads_async(
            universe=list(batch_ids),
            fields=RefData.lseg_fields(),
            start_date=start_date,
            end_date=end_date,
        )
        observations = parse_observations(payloads, batch_ids, start_date, end_date)
        if not observations:
            logger.warning(f"{label}: no valid observations")
            continue

        data = ref_data_to_dataframe(observations)
        saved += await asyncio.to_thread(write_ref_data_to_postgres, data)

    logger.info(f"{product_name}: {saved:,} upserted observations")
    return saved


async def process_products(
    product_names: list[str],
    maturity_date: Date | None,
    start_date: Date,
    end_date: Date,
    batch_size: int,
) -> int:
    slots = asyncio.Semaphore(MAX_PRODUCTS)

    async with LsegDataProvider(max_concurrency=MAX_LSEG_CALLS) as provider:

        async def run(product_name: str) -> int:
            async with slots:
                return await process_product(
                    provider,
                    product_name,
                    maturity_date,
                    start_date,
                    end_date,
                    batch_size,
                )

        # One failed product must not cancel the others
        results = await asyncio.gather(*map(run, product_names), return_exceptions=True)

    saved = 0
    failed: list[str] = []
    for product_name, result in zip(product_names, results, strict=True):
        if isinstance(result, BaseException):
            logger.error(f"{product_name} failed: {result!r}")
            failed.append(product_name)
        else:
            saved += result

    if failed:
        raise RuntimeError(
            f"{len(failed):,} products failed (others saved {saved:,} observations): {failed}"
        )
    return saved


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Ingest option reference data.")

    parser.add_argument("--product", help="One product (default: all USD products)")
    parser.add_argument("--maturity-date", type=Date.fromisoformat)
    parser.add_argument("--start-date", type=Date.fromisoformat, default=None)
    parser.add_argument("--end-date", type=Date.fromisoformat, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    return args


def main() -> None:
    args = parse_args()
    started = perf_counter()

    start_date = (
        args.start_date
        if args.start_date is not None
        else get_last_trading_day(TradingCalendar.NASDAQ, n_last=2)
    )
    end_date = (
        args.end_date
        if args.end_date is not None
        else get_last_trading_day(TradingCalendar.NASDAQ, n_last=1)
    )
    if end_date < start_date:
        raise ValueError("End date must be on or after start date")

    product_names = [args.product] if args.product else load_product_names()
    if not product_names:
        logger.warning("No products found")
        return

    logger.info(
        f"Fetching reference data for {len(product_names):,} products "
        f"from {start_date} to {end_date}. Batch size: {args.batch_size}."
    )

    saved = asyncio.run(
        process_products(
            product_names, args.maturity_date, start_date, end_date, args.batch_size
        )
    )

    elapsed = perf_counter() - started
    logger.info(
        f"Completed reference data ingestion: "
        f"{saved:,} upserted observations "
        f"in {elapsed:.2f} seconds "
        f"({saved / elapsed:,.2f} observations/second)"
    )


if __name__ == "__main__":
    main()
