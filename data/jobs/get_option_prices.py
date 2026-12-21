from __future__ import annotations

from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor
from datetime import date as Date
from itertools import batched
from threading import Lock
from time import monotonic, sleep

import polars as pl
from httpx import TransportError
from lseg.data.errors import LDError

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model.products import Product
from exfa.provider import LsegSchemaError
from exfa.provider.option_quotes import (
    fetch_option_closes,
    format_option_history_ric,
    resolve_option_rics,
    write_option_reference_prices,
)
from exfa.utils import get_last_business_date, logger

RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}
REQUEST_INTERVAL = 0.30


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description="Load daily LSEG closes for stored PostgreSQL option instruments."
    )
    parser.add_argument("--product", help="Exact product name in PostgreSQL, for example AAPL")
    parser.add_argument(
        "--maturity-date",
        "--maturity",
        type=Date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="Exact option expiry",
    )
    parser.add_argument("--start-date", type=Date.fromisoformat)
    parser.add_argument("--end-date", type=Date.fromisoformat)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="Option contracts per PostgreSQL write batch",
    )

    args = parser.parse_args()
    if (
        args.start_date is not None
        and args.end_date is not None
        and args.end_date < args.start_date
    ):
        parser.error("--end-date must be on or after --start-date.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    return args


def load_product_closes(
    provider: LsegDataProvider[pl.DataFrame],
    postgres: PostgresProvider[pl.DataFrame],
    product: Product,
    start: Date,
    end: Date,
    maturity_date: Date | None,
    batch_size: int,
) -> tuple[int, int]:
    """
    Download closes with paced requests and commit each batch independently.
    """

    first_expiry = maturity_date or start
    maturity_ids = postgres.find_maturities(product.product_id, first_expiry, maturity_date)
    instruments = postgres.get_instruments(
        maturity_ids=maturity_ids,
        columns=(
            "instrument_id",
            "maturity_id",
            "strike",
            "option_type",
            "exercise_type",
            "currency",
            "lseg_ric",
        ),
    )
    if instruments.is_empty():
        return 0, 0

    maturities = postgres.get_maturities(maturity_ids, columns=("maturity_id", "maturity_date"))
    instruments = instruments.join(maturities, on="maturity_id", validate="m:1")
    missing_rics = instruments.filter(pl.col("lseg_ric").is_null())
    if not missing_rics.is_empty() and product.underlying_ric is not None:
        resolved = resolve_option_rics(
            provider,
            missing_rics.with_columns(pl.lit(product.underlying_ric).alias("underlying_ric")),
        )
        instruments = instruments.join(
            resolved.select("instrument_id", "ric"), on="instrument_id", how="left", validate="1:1"
        ).with_columns(pl.coalesce("lseg_ric", "ric").alias("lseg_ric"))

    contracts = instruments.filter(pl.col("lseg_ric").is_not_null()).select(
        "instrument_id", "maturity_date", "lseg_ric"
    )
    if contracts.height < instruments.height:
        logger.warning(
            f"{product}: skipping {instruments.height - contracts.height:,} instruments without a RIC"
        )
    logger.info(f"{product}: found {contracts.height:,} stored option contracts for pricing")
    as_of = Date.today()
    pace = Lock()
    next_request = 0.0

    def fetch(ric: str, last_date: Date) -> dict[Date, float] | None:
        nonlocal next_request
        for attempt in range(3):
            with pace:
                sleep(max(0.0, next_request - monotonic()))
                next_request = monotonic() + REQUEST_INTERVAL
            try:
                return fetch_option_closes(provider, ric, start, last_date)
            except (LDError, TransportError) as error:
                if attempt == 2 or (
                    isinstance(error, LDError) and error.code not in RETRYABLE_CODES
                ):
                    raise
                sleep(2**attempt)
        raise AssertionError("Option close request did not complete")

    def price_instrument(
        contract: tuple[str, Date, str],
    ) -> tuple[list[tuple[Date, str, float]], tuple[str, Exception] | None, bool]:
        instrument_id, expiry, ric = contract
        history_ric = format_option_history_ric(ric, expiry, as_of)
        try:
            prices = fetch(history_ric, min(end, expiry))
        except (LDError, TransportError, LsegSchemaError) as error:
            return [], (history_ric, error), False
        observations = [(date, instrument_id, price) for date, price in (prices or {}).items()]
        return observations, None, prices is None

    saved = failed = processed = unavailable = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        for batch in batched(contracts.iter_rows(), batch_size, strict=False):
            observations: list[tuple[Date, str, float]] = []
            errors: list[tuple[str, Exception]] = []
            for prices, error, missing_history in executor.map(price_instrument, batch):
                observations.extend(prices)
                if error is not None:
                    errors.append(error)
                unavailable += missing_history
            if observations:
                saved += write_option_reference_prices(
                    postgres,
                    pl.DataFrame(
                        observations, schema=["date", "instrument_id", "close"], orient="row"
                    ),
                )
            failed += len(errors)
            processed += len(batch)
            if errors:
                ric, error = errors[0]
                logger.warning(
                    f"{product}: {len(errors):,} requests failed in batch, including {ric}: {error}"
                )
            logger.info(
                f"{product}: checked {processed:,}/{contracts.height:,} contracts, saved {saved:,} closes"
            )
    if unavailable:
        logger.warning(
            f"{product}: LSEG Historical Pricing unavailable for {unavailable:,} RICs"
        )
    return saved, failed


def main() -> None:
    args = parse_args()
    start = args.start_date or args.end_date or get_last_business_date()
    end = args.end_date or start
    if args.maturity_date is not None and args.maturity_date < start:
        logger.info("Maturity precedes the requested pricing dates")
        return

    adapter = PolarsAdapter()
    saved = failed = 0
    with PostgresProvider(adapter=adapter) as postgres:
        product_ids = postgres.find_products(args.product)
        products = postgres.get_products(product_ids)
        if products.is_empty():
            logger.warning(f"No stored products match {args.product!r}")
            return
        with LsegDataProvider(adapter=adapter) as provider:
            for row in products.iter_rows(named=True):
                product = Product.model_validate(row)
                count, failures = load_product_closes(
                    provider,
                    postgres,
                    product,
                    start,
                    end,
                    args.maturity_date,
                    args.batch_size,
                )
                saved += count
                failed += failures

    table = tables_registry.OptionReferencePrices_Table
    logger.info(f"Upserted {saved:,} daily option observations in {table.qualified_name}")
    if failed:
        raise SystemExit(f"{failed:,} LSEG requests failed. Successful batches were saved.")


if __name__ == "__main__":
    main()
