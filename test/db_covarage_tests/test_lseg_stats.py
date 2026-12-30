from __future__ import annotations

from argparse import ArgumentParser
from bisect import bisect_right
from datetime import date as Date
from datetime import timedelta as TimeDelta
from itertools import groupby

import polars as pl
from pytest import CaptureFixture

from exfa.config import TradingCalendar, tables_registry
from exfa.provider import PolarsAdapter, PostgresProvider
from exfa.utils.dates import compute_us_monthly_expiry, get_last_trading_day, get_trading_days

MIN_INSTRUMENTS = 10
REFERENCE_SESSIONS = 5
INSTRUMENT_EXAMPLES = 5


def read_coverage_rows(
    provider: PostgresProvider[pl.DataFrame], product: str, year: int | None
) -> pl.DataFrame:
    """
    Return stored contracts and their reference date bounds, retaining empty catalog levels.
    """

    return provider.read_query(
        """
        SELECT p.name, p.underlying_ric, p.underlying_currency, m.maturity_date,
               i.instrument_name, NULLIF(BTRIM(i.lseg_ric), '') AS lseg_ric,
               ref.first_date, ref.last_date
        FROM {} AS p
        LEFT JOIN {} AS m ON m.product_id = p.product_id
            AND m.maturity_date BETWEEN %(first_maturity)s AND %(last_maturity)s
        LEFT JOIN {} AS i ON i.maturity_id = m.maturity_id
        LEFT JOIN LATERAL (
            SELECT MIN(date) AS first_date, MAX(date) AS last_date
            FROM {} AS r
            WHERE r.instrument_id = i.instrument_id
        ) AS ref ON TRUE
        WHERE p.name = %(product)s
        ORDER BY p.name, m.maturity_date, i.strike, i.option_type
        """,
        {
            "product": product,
            "first_maturity": Date(year, 1, 1) if year is not None else Date.min,
            "last_maturity": Date(year, 12, 31) if year is not None else Date.max,
        },
        tables=(
            tables_registry.Products_Table,
            tables_registry.Maturities_Table,
            tables_registry.Instruments_Table,
            tables_registry.LSEG_OptionReferenceData_Table,
        ),
    )


def format_date_range(first: Date | None, last: Date | None) -> str:
    return f"{first} to {last}" if first is not None else "none"


def print_coverage(
    rows: pl.DataFrame,
    *,
    as_of: Date,
    min_instruments: int,
    year: int | None = None,
    all_instruments: bool = False,
    summary: bool = False,
) -> None:
    """
    Print per-product fetch decisions with details for flagged maturities and contracts.
    """

    if rows.is_empty():
        print("No matching products in the catalog.")
        return

    earliest_maturity = min(rows["maturity_date"].drop_nulls(), default=as_of)
    sessions = get_trading_days(
        min(earliest_maturity, as_of) - TimeDelta(days=30), as_of, TradingCalendar.NASDAQ
    )
    monthly_expiries = (
        {compute_us_monthly_expiry(year, month) for month in range(1, 13)}
        if year is not None
        else set()
    )
    for product, product_rows in groupby(
        rows.iter_rows(named=True), key=lambda row: row["name"]
    ):
        contracts = list(product_rows)
        product_row = contracts[0]
        maturities = {
            maturity: list(instruments)
            for maturity, instruments in groupby(
                contracts, key=lambda row: row["maturity_date"]
            )
            if maturity is not None
        }
        missing_maturities = (
            monthly_expiries - maturities.keys()
            if product_row["underlying_currency"] == "US Dollar"
            else set()
        )
        instrument_gaps = 0
        reference_gaps = 0
        usable_instruments = 0
        details = []
        for maturity in sorted(maturities.keys() | missing_maturities):
            if maturity in missing_maturities:
                details.append(
                    f"  {maturity} | expected US monthly expiry absent from catalog"
                )
                continue

            instruments = [
                row for row in maturities[maturity] if row["instrument_name"] is not None
            ]
            usable = sum(row["lseg_ric"] is not None for row in instruments)
            usable_instruments += usable
            needs_instruments = usable < min_instruments or usable < len(instruments)
            instrument_gaps += needs_instruments

            session_index = bisect_right(sessions, min(maturity, as_of))
            expected_first = sessions[session_index - REFERENCE_SESSIONS]
            expected_last = sessions[session_index - 1]
            issues = []
            missing_reference = 0
            short_reference = 0
            for row in instruments:
                first, last = row["first_date"], row["last_date"]
                if row["lseg_ric"] is None:
                    issue = "missing LSEG RIC"
                elif first is None:
                    issue = "no reference data"
                    missing_reference += 1
                elif first > expected_first or last < expected_last:
                    issue = "starts late" if first > expected_first else "ends early"
                    if first > expected_first and last < expected_last:
                        issue = "starts late and ends early"
                    short_reference += 1
                else:
                    continue

                if summary or (not all_instruments and len(issues) >= INSTRUMENT_EXAMPLES):
                    continue
                ric = f" ({row['lseg_ric']})" if row["lseg_ric"] is not None else ""
                issues.append(
                    f"    {row['instrument_name']}{ric} | {issue} | "
                    f"ref {format_date_range(first, last)}"
                )

            reference_gaps += missing_reference + short_reference
            issue_count = len(instruments) - usable + missing_reference + short_reference
            if not summary and (needs_instruments or issue_count):
                instrument_status = (
                    "fetch instruments" if needs_instruments else "instruments OK"
                )
                details.append(
                    f"  {maturity} | {usable}/{len(instruments)} instruments with RICs "
                    f"({instrument_status}) | {missing_reference} no ref, "
                    f"{short_reference} short ref | target {expected_first} to {expected_last}"
                )
                details.extend(issues)
                if issue_count > len(issues):
                    details.append(
                        f"    … {issue_count - len(issues):,} more (use --all-instruments)"
                    )

        if instrument_gaps:
            instrument_status = f"fetch ({instrument_gaps:,} stored maturities flagged)"
        elif missing_maturities or not maturities:
            instrument_status = "blocked (discover maturities)"
        else:
            instrument_status = "OK"
        if missing_maturities:
            instrument_status += f", {len(missing_maturities):,} expected maturities missing"

        if reference_gaps:
            reference_status = (
                f"fetch ({reference_gaps:,}/{usable_instruments:,} RICs flagged)"
            )
        elif usable_instruments:
            reference_status = f"OK for {usable_instruments:,} stored RICs"
        else:
            reference_status = "blocked (no stored instrument RICs)"

        first_ref = min(
            (row["first_date"] for row in contracts if row["first_date"] is not None),
            default=None,
        )
        last_ref = max(
            (row["last_date"] for row in contracts if row["last_date"] is not None),
            default=None,
        )
        underlying_status = " | no underlying RIC" if not product_row["underlying_ric"] else ""
        print(
            f"{product} | {len(maturities):,} maturities "
            f"({format_date_range(min(maturities, default=None), max(maturities, default=None))}) "
            f"| instruments {instrument_status} | ref_data {reference_status} "
            f"| ref {format_date_range(first_ref, last_ref)}{underlying_status}",
            flush=True,
        )
        if not summary:
            for detail in details:
                print(detail)


def report_coverage(
    product: str | None = None,
    year: int | None = None,
    min_instruments: int = MIN_INSTRUMENTS,
    all_instruments: bool = False,
    summary: bool = False,
) -> None:
    as_of = get_last_trading_day(TradingCalendar.NASDAQ)
    print(
        f"Coverage through {as_of} | minimum {min_instruments} instruments with LSEG RICs "
        f"per maturity | reference bounds checked against {REFERENCE_SESSIONS} Nasdaq "
        "sessions through the earlier of expiry and the report date"
    )

    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        products = (
            [product]
            if product is not None
            else provider.get_products(columns=["name"])["name"]
        )
        if len(products) == 0:
            print("No matching products in the catalog.")
            return
        for product_name in products:
            print_coverage(
                read_coverage_rows(provider, product_name, year),
                as_of=as_of,
                min_instruments=min_instruments,
                year=year,
                all_instruments=all_instruments,
                summary=summary,
            )


def test_product_stats(capsys: CaptureFixture[str]) -> None:
    with capsys.disabled():
        report_coverage(summary=True)


def main() -> None:
    parser = ArgumentParser(
        description="Report LSEG instrument and option reference coverage."
    )
    parser.add_argument("--product", help="Exact catalog product name")
    parser.add_argument(
        "--year", type=int, help="Filter maturities and check US Dollar monthly expiries"
    )
    parser.add_argument("--min-instruments", type=int, default=MIN_INSTRUMENTS)
    detail = parser.add_mutually_exclusive_group()
    detail.add_argument("--summary", action="store_true", help="Show one line per product")
    detail.add_argument(
        "--details", action="store_true", help="Show flagged maturities across products"
    )
    detail.add_argument(
        "--all-instruments", action="store_true", help="Show every flagged instrument"
    )
    args = parser.parse_args()
    if args.year is not None and not 1 <= args.year <= 9999:
        parser.error("--year must be between 1 and 9999")
    if args.min_instruments < 1:
        parser.error("--min-instruments must be positive")

    summary = args.summary or (
        args.product is None and not (args.details or args.all_instruments)
    )
    report_coverage(
        args.product, args.year, args.min_instruments, args.all_instruments, summary
    )


if __name__ == "__main__":
    main()
