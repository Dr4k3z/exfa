from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from datetime import date as Date
from uuid import UUID

import polars as pl

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model.instruments import Instrument
from exfa.data_model.maturities import Maturity
from exfa.data_model.products import Product
from exfa.data_model.utils import format_strike
from exfa.provider.option_quotes import (
    enrich_option_exercise_styles,
    parse_listed_instrument,
    write_option_table,
)
from exfa.utils import logger

INSTRUMENT_SCHEMA = {
    "instrument_id": pl.String,
    "maturity_id": pl.String,
    "name": pl.String,
    "strike": pl.String,
    "option_type": pl.String,
    "exercise_type": pl.String,
    "currency": pl.String,
}


def build_instruments(
    maturity: Maturity, hits: Sequence[dict[str, object]], max_strikes: int | None
) -> list[Instrument]:
    """
    Validate listed options and select one RIC per strike and side.
    """

    instruments: dict[UUID, tuple[str, Instrument]] = {}
    for hit in hits:
        instrument = parse_listed_instrument(maturity, hit)
        if instrument is None:
            continue
        ric = str(hit["RIC"]).strip()
        selected = instruments.get(instrument.instrument_id)
        if selected is None or ric < selected[0]:
            instruments[instrument.instrument_id] = (ric, instrument)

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
                    maturity, enrich_option_exercise_styles(provider, hits[ric]), max_strikes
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
    Store canonical names and preserve instrument IDs and quote metadata on reruns.
    """

    if not instruments:
        return
    rows = pl.DataFrame(
        [
            (
                str(instrument.instrument_id),
                str(instrument.maturity_id),
                instrument.instrument_name,
                format_strike(instrument.strike),
                instrument.option_type,
                instrument.exercise_type,
                instrument.currency,
            )
            for instrument in instruments
        ],
        schema=INSTRUMENT_SCHEMA,
        orient="row",
    )
    keys = ("maturity_id", "strike", "option_type")
    with postgres.connection.transaction():
        write_option_table(
            postgres,
            tables_registry.Instruments_Table,
            rows,
            keys,
            immutable_columns=("instrument_id", "exercise_type", "currency"),
        )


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
        maturity_rows = postgres.get_maturities(maturity_ids, without_instruments=True)
        if maturity_rows.is_empty():
            logger.info("No matching maturities need instruments")
            return
        products = {
            row["product_id"]: Product.model_validate(row)
            for row in postgres.get_products(
                [UUID(value) for value in maturity_rows["product_id"].unique()]
            ).iter_rows(named=True)
        }
        maturities = [
            Maturity(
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
