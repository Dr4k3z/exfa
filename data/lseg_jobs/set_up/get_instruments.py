from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import date as Date
from datetime import timedelta as TimeDelta
from decimal import Decimal, InvalidOperation
from itertools import batched
from uuid import UUID

import polars as pl
from lseg.data.errors import LDError
from psycopg import sql

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model import Instrument, Maturity, Product
from exfa.data_model.utils import OptionType
from exfa.provider.lseg import LsegSchemaError
from exfa.provider.lseg.lseg_provider import (
    parse_date,
    parse_exercise_type,
    parse_option_type,
)
from exfa.utils import logger
from exfa.utils.dates import compute_us_monthly_expiry, compute_year_bounds

ARCHIVE_FIELDS = ("TRDPRC_1", "THEO_VALUE", "IMP_VOLT")
ARCHIVE_UNIVERSE_NOT_FOUND = "TS.Interday.UserRequestError.70005"


def parse_listed_instrument(maturity: Maturity, hit: Mapping[str, object]) -> Instrument | None:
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


def format_archived_opra_ric(root: str, expiry: Date, strike: Decimal, side: OptionType) -> str:
    """
    Format a standard expired OPRA option with a strike below 10,000.
    """

    month = "ABCDEFGHIJKL"[expiry.month - 1]
    listing_month = month if side == "C" else "MNOPQRSTUVWX"[expiry.month - 1]
    strike_scale = 100 if strike < 1000 else 10
    scaled_strike = strike * strike_scale
    if not 0 < strike < 10_000 or scaled_strike != scaled_strike.to_integral_value():
        raise ValueError(f"Strike {strike} cannot be encoded with five OPRA strike digits")
    if strike >= 1000:
        listing_month = listing_month.lower()
    year = expiry.year % 100
    return (
        f"{root}{listing_month}{expiry.day:02d}{year:02d}"
        f"{int(scaled_strike):05d}.U^{month}{year:02d}"
    )


def iter_archived_instrument_batches(
    provider: LsegDataProvider[pl.DataFrame],
    maturity: Maturity,
    root: str,
    strikes: Sequence[Decimal],
    max_strikes: int | None,
) -> Iterator[list[Instrument]]:
    """
    Yield confirmed archived options after each historical request.
    """

    expiry = maturity.maturity_date
    sides: tuple[OptionType, ...] = ("C", "P")
    remaining_strikes = max_strikes
    # Keep both sides in the same request and apply the limit in strike order.
    for strike_batch in batched(sorted(set(strikes)), 10, strict=False):
        candidates = {
            format_archived_opra_ric(root, expiry, strike, side): (strike, side)
            for strike in strike_batch
            for side in sides
        }
        try:
            payloads = provider.request_historical_payloads(
                tuple(candidates), expiry - TimeDelta(days=21), expiry, ARCHIVE_FIELDS
            )
        except LDError as error:
            responses = getattr(error, "response", None)
            parts = responses if isinstance(responses, list) else [responses]
            codes = {
                getattr(entry, "code", None)
                for part in parts
                for entry in getattr(part, "errors", ()) or ()
            }
            if codes == {ARCHIVE_UNIVERSE_NOT_FOUND}:
                continue
            raise

        instruments: list[Instrument] = []
        for payload in payloads:
            if payload.ric not in candidates:
                raise LsegSchemaError(f"Unexpected archived option RIC {payload.ric!r}")
            if not any(
                record.get(field) is not None
                for record in payload.iter_records()
                for field in ARCHIVE_FIELDS
            ):
                continue
            strike, side = candidates[payload.ric]
            instruments.append(
                Instrument(
                    maturity=maturity,
                    strike=strike,
                    option_type=side,
                    exercise_type="A",
                    currency="USD",
                    lseg_ric=payload.ric,
                )
            )

        if not instruments:
            continue
        if remaining_strikes is not None:
            selected_strikes = set(
                sorted({item.strike for item in instruments})[:remaining_strikes]
            )
            instruments = [item for item in instruments if item.strike in selected_strikes]
            remaining_strikes -= len(selected_strikes)
        yield instruments
        if remaining_strikes == 0:
            return


def iter_instrument_batches(
    maturities: Sequence[Maturity],
    max_strikes: int | None,
    *,
    opra_root: str | None = None,
    archive_strikes: Sequence[Decimal] = (),
) -> Iterator[list[Instrument]]:
    """
    Yield selected contracts for each listed maturity or archived request.
    """

    today = Date.today()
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
            batches: Iterable[list[Instrument]]
            if expiry < today:
                if opra_root is None:
                    logger.warning(f"{ric}: use --opra-root to look up expired expiry {expiry}")
                    continue
                batches = iter_archived_instrument_batches(
                    provider, maturity, opra_root, archive_strikes, max_strikes
                )
            else:
                hits = provider.request_option_contracts(ric, expiry, expiry, exact_rics=True)
                batches = (
                    build_instruments(
                        maturity,
                        provider.enrich_option_exercise_styles(hits[ric]),
                        max_strikes,
                    ),
                )

            found = False
            for instruments in batches:
                if instruments:
                    found = True
                    yield instruments
            if not found:
                logger.warning(f"No eligible option contracts for {ric} on {expiry}")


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
            exercise_type = COALESCE(existing.exercise_type, EXCLUDED.exercise_type),
            currency = COALESCE(existing.currency, EXCLUDED.currency),
            lseg_ric = CASE
                WHEN (NULLIF(BTRIM(existing.lseg_ric), '') IS NULL
                    OR existing.lseg_ric = split_part(EXCLUDED.lseg_ric, '^', 1)
                )
                    AND (existing.exercise_type IS NULL OR existing.exercise_type = EXCLUDED.exercise_type)
                    AND (existing.currency IS NULL OR EXCLUDED.currency IS NULL
                        OR existing.currency = EXCLUDED.currency)
                THEN EXCLUDED.lseg_ric
                ELSE existing.lseg_ric
            END
        """).format(tables_registry.Instruments_Table.identifier)
    with postgres.connection.transaction(), postgres.connection.cursor() as cursor:
        cursor.executemany(query, (instrument.to_db_row() for instrument in instruments))

    logger.info(f"Saved {len(instruments)} instruments")


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Load LSEG option instruments into PostgreSQL.")
    parser.add_argument("--product", help="Exact product name in PostgreSQL, for example AAPL")
    expiry_filter = parser.add_mutually_exclusive_group()
    expiry_filter.add_argument(
        "--maturity-date",
        "--maturity",
        type=Date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="Exact maturity date in PostgreSQL",
    )
    # expiry_filter.add_argument(
    #     "--year", type=int, help="Standard US monthly expiries in this year"
    # )
    expiry_filter.add_argument(
        "--year", type=int, help="Standard US monthly expiries in this year (default: 2027)"
    )
    parser.add_argument(
        "--opra-root", help="OPRA root for expired standard US equity or ETF options"
    )
    parser.add_argument(
        "--strike-range",
        nargs=3,
        type=Decimal,
        metavar=("FIRST", "LAST", "STEP"),
        help="Candidate strikes to search for expired options, inclusive",
    )
    parser.add_argument(
        "--max-strikes",
        type=int,
        help="Limit to this many distinct strikes per maturity, lowest first",
    )
    args = parser.parse_args()
    if args.year is None and args.maturity_date is None:
        args.year = 2027
    if args.max_strikes is not None and args.max_strikes < 1:
        parser.error("--max-strikes must be positive.")
    if args.year is not None and not 1 <= args.year <= 9999:
        parser.error("--year must be between 1 and 9999.")
    if (args.opra_root is None) != (args.strike_range is None):
        parser.error("--opra-root and --strike-range must be supplied together.")
    args.archive_strikes = []
    if args.opra_root is not None:
        if not args.product:
            parser.error("--opra-root requires --product.")
        if not args.opra_root.isascii() or not args.opra_root.isalnum():
            parser.error("--opra-root must contain only ASCII letters and digits.")
        args.opra_root = args.opra_root.upper()
        first, last, step = args.strike_range
        if not all(value.is_finite() for value in (first, last, step)) or not (
            0 < first <= last < 10_000 and step >= Decimal("0.01")
        ):
            parser.error("--strike-range requires 0 < FIRST <= LAST < 10000 and STEP >= 0.01.")
        for position in range(int((last - first) // step) + 1):
            strike = first + position * step
            try:
                format_archived_opra_ric(args.opra_root, Date(2000, 1, 1), strike, "C")
            except ValueError as error:
                parser.error(str(error))
            args.archive_strikes.append(strike)
    return args


def find_maturities_without_lseg_instruments(
    provider: PostgresProvider[pl.DataFrame],
    product_ids: Sequence[UUID] | None = None,
    min_maturity_date: Date | None = None,
    max_maturity_date: Date | None = None,
) -> list[UUID]:
    """
    Find catalog expiries with no usable LSEG instrument RICs.
    """

    df = provider.read_query(
        """
        SELECT m.maturity_id
        FROM {} AS m
        WHERE (
            %(product_ids)s::UUID[] IS NULL
            OR m.product_id = ANY(%(product_ids)s::UUID[])
        )
        AND (
            %(min_maturity_date)s::DATE IS NULL
            OR m.maturity_date >= %(min_maturity_date)s::DATE
        )
        AND (
            %(max_maturity_date)s::DATE IS NULL
            OR m.maturity_date <= %(max_maturity_date)s::DATE
        )
        AND NOT EXISTS (
            SELECT 1
            FROM {} AS i
            WHERE i.maturity_id = m.maturity_id
              AND NULLIF(BTRIM(i.lseg_ric), '') IS NOT NULL
        )
        ORDER BY m.product_id, m.maturity_date
        """,
        {
            "product_ids": (list(product_ids) if product_ids is not None else None),
            "min_maturity_date": min_maturity_date,
            "max_maturity_date": max_maturity_date,
        },
        tables=(tables_registry.Maturities_Table, tables_registry.Instruments_Table),
    )

    return [UUID(value) for value in df["maturity_id"].to_list()]


def main() -> None:
    args = parse_args()

    with PostgresProvider(adapter=PolarsAdapter()) as postgres:
        product_ids = postgres.find_products(args.product) if args.product is not None else None
        if product_ids == []:
            logger.warning(f"No stored product named {args.product!r}")
            return

        first_expiry = last_expiry = args.maturity_date

        if args.year is not None:
            first_expiry, last_expiry = compute_year_bounds(args.year)

        maturity_ids = find_maturities_without_lseg_instruments(
            postgres,
            product_ids=product_ids,
            min_maturity_date=first_expiry,
            max_maturity_date=last_expiry,
        )

        if not maturity_ids:
            logger.info("No matching maturities need instruments")
            return

        maturity_rows = postgres.get_maturities(maturity_ids)

        if args.year is not None:
            monthly_expiries = [
                compute_us_monthly_expiry(args.year, month) for month in range(1, 13)
            ]
            maturity_rows = maturity_rows.filter(pl.col("maturity_date").is_in(monthly_expiries))
        if maturity_rows.is_empty():
            logger.info("No matching maturities need LSEG instruments")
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

        logger.info(f"Found {len(maturities):,} maturities without LSEG instruments")

        saved = 0
        for instruments in iter_instrument_batches(
            maturities,
            args.max_strikes,
            opra_root=args.opra_root,
            archive_strikes=args.archive_strikes,
        ):
            save_instruments(postgres, instruments)
            saved += len(instruments)

    logger.info(f"Saved {saved:,} instruments")


if __name__ == "__main__":
    main()
