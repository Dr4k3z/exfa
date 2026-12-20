from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date as Date
from decimal import Decimal
from itertools import batched
from threading import Lock
from time import monotonic, sleep
from uuid import UUID

import polars as pl
from httpx import TransportError
from lseg.data.errors import LDError

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model.instruments import Instrument
from exfa.data_model.maturities import Maturity
from exfa.data_model.products import Product
from exfa.data_model.utils import OptionType, format_strike
from exfa.provider import LsegSchemaError
from exfa.provider.lseg_provider import parse_date
from exfa.provider.option_quotes import (
    enrich_option_exercise_styles,
    fetch_option_closes,
    parse_listed_instrument,
    parse_option_type,
    write_option_reference_prices,
    write_option_table,
)
from exfa.utils import get_last_business_date, logger

type ContractTerms = tuple[Date, Decimal, OptionType]
type OptionQuotes = Sequence[tuple[str, Instrument]]
type PricedInstrument = tuple[Instrument, dict[Date, float]]

RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}
REQUEST_INTERVAL = 0.30


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description="Discover listed options and load their daily LSEG closes into PostgreSQL."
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


def match_option_terms(
    instrument: Instrument, exercise_type: str, currency: str | None
) -> bool:
    return instrument.exercise_type == exercise_type and (
        instrument.currency is None or currency is None or instrument.currency == currency
    )


def discover_option_quotes(
    provider: LsegDataProvider[pl.DataFrame],
    product: Product,
    first_expiry: Date,
    last_expiry: Date | None,
    stored_instruments: pl.DataFrame,
) -> list[OptionQuotes]:
    """
    Group listed quotes by catalog key and put standard contracts first.
    """

    underlying = product.underlying_ric
    if underlying is None:
        return []
    hits = provider.request_option_contracts(
        underlying, first_expiry, last_expiry, exact_rics=True
    )[underlying]
    stored = {
        (expiry, Decimal(strike), side): (exercise_type, currency)
        for expiry, strike, side, exercise_type, currency in stored_instruments.select(
            "maturity_date", "strike", "option_type", "exercise_type", "currency"
        ).iter_rows()
    }
    maturities: dict[Date, Maturity] = {}
    groups: dict[ContractTerms, list[tuple[bool, str, Instrument]]] = {}
    seen: dict[str, Instrument] = {}
    for hit in enrich_option_exercise_styles(provider, hits):
        expiry_time = parse_date(hit.get("ExpiryDate"))
        if expiry_time is None:
            continue
        expiry = expiry_time.date()
        if expiry < first_expiry or (last_expiry is not None and expiry > last_expiry):
            continue
        if expiry not in maturities:
            maturities[expiry] = Maturity(product=product, maturity_date=expiry)
        instrument = parse_listed_instrument(maturities[expiry], hit)
        if (
            instrument is None
            and (side := parse_option_type(hit.get("CallPutOption"))) is not None
        ):
            strike = Decimal(str(hit.get("StrikePrice")))
            stored_terms = stored.get((expiry, strike, side)) if strike.is_finite() else None
            if stored_terms is not None:
                instrument = parse_listed_instrument(
                    maturities[expiry], hit | {"ExerciseStyle": stored_terms[0]}
                )
        if instrument is None:
            continue
        terms = expiry, instrument.strike, instrument.option_type
        if terms in stored and not match_option_terms(instrument, *stored[terms]):
            continue
        ric = str(hit["RIC"]).strip()
        if ric in seen:
            if seen[ric] != instrument:
                raise LsegSchemaError(f"Conflicting contract definitions for {ric}")
            continue
        seen[ric] = instrument
        groups.setdefault(terms, []).append(
            (hit.get("ContractType") != "Standard", ric, instrument)
        )

    return [
        [
            (ric, instrument)
            for _, ric, instrument in sorted(groups[terms], key=lambda q: q[:2])
        ]
        for terms in sorted(groups)
    ]


def save_option_closes(
    postgres: PostgresProvider[pl.DataFrame], priced: Sequence[PricedInstrument]
) -> int:
    """
    Insert the priced catalog entries and write closes under the actual PostgreSQL IDs.
    """

    if not priced:
        return 0
    maturities = {
        instrument.maturity.maturity_date: instrument.maturity for instrument, _ in priced
    }
    product_id = priced[0][0].product_id
    maturity_rows = pl.DataFrame(
        [
            (str(m.maturity_id), str(m.product_id), m.maturity_date)
            for m in maturities.values()
        ],
        schema=["maturity_id", "product_id", "maturity_date"],
        orient="row",
    )
    with postgres.connection.transaction():
        write_option_table(
            postgres,
            tables_registry.Maturities_Table,
            maturity_rows,
            ("product_id", "maturity_date"),
            immutable_columns=maturity_rows.columns,
        )
        stored_maturities = postgres.get_maturities(
            postgres.find_maturities(product_id, min(maturities), max(maturities))
        )
        maturity_ids = dict(
            stored_maturities.select("maturity_date", "maturity_id").iter_rows()
        )
        rows = []
        for instrument, _ in priced:
            maturity_id = UUID(maturity_ids[instrument.maturity.maturity_date])
            if maturity_id != instrument.maturity_id:
                maturity = instrument.maturity.model_copy(update={"maturity_id": maturity_id})
                instrument = Instrument(
                    maturity=maturity,
                    strike=instrument.strike,
                    option_type=instrument.option_type,
                    exercise_type=instrument.exercise_type,
                    currency=instrument.currency,
                )
            rows.append(
                (
                    str(instrument.instrument_id),
                    str(maturity_id),
                    instrument.instrument_name,
                    format_strike(instrument.strike),
                    instrument.option_type,
                    instrument.exercise_type,
                    instrument.currency,
                )
            )
        instrument_rows = pl.DataFrame(
            rows,
            schema={
                "instrument_id": pl.String,
                "maturity_id": pl.String,
                "name": pl.String,
                "strike": pl.String,
                "option_type": pl.String,
                "exercise_type": pl.String,
                "currency": pl.String,
            },
            orient="row",
        )
        write_option_table(
            postgres,
            tables_registry.Instruments_Table,
            instrument_rows,
            ("maturity_id", "strike", "option_type"),
            immutable_columns=instrument_rows.columns,
        )
        stored = {
            (row["maturity_date"], row["strike"], row["option_type"]): row
            for row in postgres.get_instruments(
                maturity_ids=[UUID(maturity_ids[expiry]) for expiry in maturities]
            ).iter_rows(named=True)
        }
        observations: list[tuple[Date, str, float]] = []
        for instrument, closes in priced:
            row = stored[
                (
                    instrument.maturity.maturity_date,
                    format_strike(instrument.strike),
                    instrument.option_type,
                )
            ]
            if not match_option_terms(instrument, row["exercise_type"], row["currency"]):
                raise ValueError(f"Stored terms differ for {instrument.instrument_name}")
            observations.extend(
                (date, row["instrument_id"], price) for date, price in closes.items()
            )
        return write_option_reference_prices(
            postgres,
            pl.DataFrame(
                observations, schema=["date", "instrument_id", "close"], orient="row"
            ),
        )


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
    instruments = postgres.get_instruments(maturity_ids=maturity_ids)
    groups = discover_option_quotes(
        provider, product, first_expiry, maturity_date, instruments
    )
    logger.info(f"{product}: found {len(groups):,} option contracts for pricing")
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

    def price_quotes(
        quotes: OptionQuotes,
    ) -> tuple[PricedInstrument | None, list[tuple[str, Exception]], int]:
        selected = None
        closes: dict[Date, float] = {}
        errors: list[tuple[str, Exception]] = []
        unavailable = 0
        last_date = min(end, quotes[0][1].maturity.maturity_date)
        for ric, instrument in quotes:
            if selected is not None and not match_option_terms(
                instrument, selected.exercise_type, selected.currency
            ):
                continue
            try:
                prices = fetch(ric, last_date)
            except (LDError, TransportError, LsegSchemaError) as error:
                errors.append((ric, error))
                continue
            if prices is None:
                unavailable += 1
                continue
            if prices:
                if selected is None or (
                    selected.currency is None and instrument.currency is not None
                ):
                    selected = instrument
                for date, price in prices.items():
                    closes.setdefault(date, price)
                if len(closes) == (last_date - start).days + 1:
                    break
        return (None if selected is None else (selected, closes)), errors, unavailable

    saved = failed = processed = unavailable = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        for batch in batched(groups, batch_size, strict=False):
            priced: list[PricedInstrument] = []
            errors: list[tuple[str, Exception]] = []
            for result, quote_errors, unavailable_quotes in executor.map(price_quotes, batch):
                if result is not None:
                    priced.append(result)
                errors.extend(quote_errors)
                unavailable += unavailable_quotes
            saved += save_option_closes(postgres, priced)
            failed += len(errors)
            processed += len(batch)
            if errors:
                ric, error = errors[0]
                logger.warning(
                    f"{product}: {len(errors):,} requests failed in batch, including {ric}: {error}"
                )
            logger.info(
                f"{product}: checked {processed:,}/{len(groups):,} contracts, saved {saved:,} closes"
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
                if product.underlying_ric is None:
                    logger.warning(f"Skipping {product} without an underlying RIC")
                    continue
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
