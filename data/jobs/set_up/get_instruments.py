from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Mapping, Sequence
from datetime import date as Date
from decimal import Decimal, InvalidOperation
from uuid import UUID

import polars as pl
from psycopg import sql

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model import Instrument, Maturity, Product
from exfa.provider.lseg import LsegSchemaError
from exfa.provider.lseg.lseg_provider import (
    parse_date,
    parse_exercise_type,
    parse_option_type,
)
from exfa.utils import logger


def parse_listed_instrument(
    maturity: Maturity, hit: Mapping[str, object]
) -> Instrument | None:
    """
    Validate an eligible option quote against its stored maturity and exercise type.
    """

    side = parse_option_type(hit.get("CallPutOption"))
    if side is None:
        return None
    ric = hit.get("RIC")
    expiry = parse_date(hit.get("ExpiryDate"))
    if not isinstance(ric, str) or not ric.strip() or expiry is None:
        raise LsegSchemaError(f"Invalid option contract for {maturity.product.name}: {hit!r}")
    if expiry.date() != maturity.maturity_date:
        raise LsegSchemaError(f"Unexpected expiry for option {ric}: {expiry.date()}")
    try:
        strike = Decimal(str(hit.get("StrikePrice")))
    except InvalidOperation as error:
        raise LsegSchemaError(
            f"Invalid option strike for {ric}: {hit.get('StrikePrice')!r}"
        ) from error
    if strike.is_finite() and strike.is_zero():
        return None
    exercise_type = parse_exercise_type(hit.get("ExerciseStyle", hit.get("ContractType")))
    if exercise_type is None:
        return None
    currency = hit.get("Currency")
    return Instrument(
        maturity=maturity,
        strike=strike,
        option_type=side,
        exercise_type=exercise_type,
        currency=(currency.strip() or None) if isinstance(currency, str) else None,
        lseg_ric=ric,
    )


def build_instruments(
    maturity: Maturity, hits: Sequence[dict[str, object]], max_strikes: int | None
) -> list[Instrument]:
    """
    Validate listed options and select one RIC per strike and side.
    """

    instruments: dict[UUID, tuple[tuple[bool, str], Instrument]] = {}
    for hit in hits:
        instrument = parse_listed_instrument(maturity, hit)
        if instrument is None:
            continue
        priority = (hit.get("ContractType") != "Standard", str(hit["RIC"]).strip())
        selected = instruments.get(instrument.instrument_id)
        if selected is None or priority < selected[0]:
            instruments[instrument.instrument_id] = (priority, instrument)

    strikes = set(sorted({item.strike for _, item in instruments.values()})[:max_strikes])
    return [item for _, item in instruments.values() if item.strike in strikes]


def load_instruments(
    maturities: Sequence[Maturity], max_strikes: int | None
) -> list[Instrument]:
    """
    Discover option contracts for the exact RIC and expiry of each stored maturity.
    """

    instruments: list[Instrument] = []
    if maturities:
        with LsegDataProvider(adapter=PolarsAdapter()) as provider:
            for maturity in maturities:
                logger.info(
                    f"Fetching instruments for product {maturity.product} on maturity {maturity.maturity_date}"
                )

                ric = maturity.product.underlying_ric
                if ric is None:
                    logger.warning(
                        f"Skipping maturity {maturity.maturity_id} without an underlying RIC"
                    )
                    continue
                expiry = maturity.maturity_date
                hits = provider.request_option_contracts(ric, expiry, expiry, exact_rics=True)
                selected = build_instruments(
                    maturity, provider.enrich_option_exercise_styles(hits[ric]), max_strikes
                )
                if not selected:
                    logger.warning(f"No eligible option contracts for {ric} on {expiry}")
                instruments.extend(selected)
    return instruments


def save_instruments(
    postgres: PostgresProvider[pl.DataFrame],
    instruments: Sequence[Instrument],
) -> None:
    """
    Store canonical names and fill missing RICs for matching catalog rows.
    """

    if not instruments:
        return
    query = sql.SQL("""
        INSERT INTO {} AS existing
            (instrument_id, maturity_id, instrument_name, strike, option_type, exercise_type, currency, lseg_ric)
        VALUES (
            %(instrument_id)s, %(maturity_id)s, %(instrument_name)s, %(strike)s,
            %(option_type)s, %(exercise_type)s, %(currency)s, %(lseg_ric)s
        )
        ON CONFLICT (maturity_id, strike, option_type) DO UPDATE SET
            instrument_name = EXCLUDED.instrument_name,
            lseg_ric = CASE
                WHEN existing.lseg_ric IS NULL
                    AND existing.exercise_type = EXCLUDED.exercise_type
                    AND (existing.currency IS NULL OR EXCLUDED.currency IS NULL
                        OR existing.currency = EXCLUDED.currency)
                THEN EXCLUDED.lseg_ric
                ELSE existing.lseg_ric
            END
        """).format(tables_registry.Instruments_Table.identifier)
    with postgres.connection.transaction(), postgres.connection.cursor() as cursor:
        cursor.executemany(query, (instrument.to_db_row() for instrument in instruments))


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Load LSEG option instruments into PostgreSQL.")
    parser.add_argument("--product", help="Exact product name in PostgreSQL, for example AAPL")
    parser.add_argument(
        "--maturity-date",
        "--maturity",
        type=Date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="Exact maturity date in PostgreSQL",
    )
    parser.add_argument(
        "--max-strikes",
        type=int,
        help="Limit to this many distinct strikes per maturity, lowest first",
    )
    args = parser.parse_args()
    if args.max_strikes is not None and args.max_strikes < 1:
        parser.error("--max-strikes must be positive.")
    return args


def main() -> None:
    args = parse_args()
    with PostgresProvider(adapter=PolarsAdapter()) as postgres:
        product_ids = (
            postgres.find_products(args.product) if args.product is not None else None
        )
        if product_ids == []:
            logger.warning(f"No stored product named {args.product!r}")
            return
        maturity_ids = None
        if product_ids is not None or args.maturity_date is not None:
            maturity_ids = postgres.find_maturities(
                product_ids,
                min_maturity_date=args.maturity_date,
                max_maturity_date=args.maturity_date,
            )
        maturity_rows = postgres.get_maturities(maturity_ids)
        if maturity_rows.is_empty():
            logger.info("No matching maturities need instruments")
            return
        products = {
            row["product_id"]: Product.from_db_row(row)
            for row in postgres.get_products(
                [UUID(value) for value in maturity_rows["product_id"].unique()]
            ).iter_rows(named=True)
        }
        maturities = [
            Maturity.model_construct(
                maturity_id=UUID(row["maturity_id"]),
                product=products[row["product_id"]],
                maturity_date=row["maturity_date"],
            )
            for row in maturity_rows.iter_rows(named=True)
        ]

        instruments = load_instruments(maturities, args.max_strikes)
        save_instruments(postgres, instruments)

    logger.info(f"Saved {len(instruments):,} instruments")


if __name__ == "__main__":
    main()
