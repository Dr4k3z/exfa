from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from contextlib import nullcontext
from datetime import date as Date

import polars as pl
from lseg.data.errors import LDError

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model import Maturity, Product
from exfa.provider.lseg.lseg_provider import DEFAULT_LOOKBACK_DAYS, DEFAULT_MAX_MATURITIES
from exfa.provider.postgres_provider import InsertResult
from exfa.utils import logger
from exfa.utils.dates import compute_us_monthly_expiry, compute_year_bounds


def find_maturity_gaps(
    postgres: PostgresProvider[pl.DataFrame],
    year: int,
    max_maturities: int,
    product_name: str | None = None,
) -> dict[Product, set[Date]]:
    """
    Return LSEG-linked products below target and the dates already stored for the year.
    """

    first, last = compute_year_bounds(year)
    rows = postgres.read_query(
        """
        SELECT p.*, m.maturity_date
        FROM {} AS p
        LEFT JOIN {} AS m ON m.product_id = p.product_id
            AND m.maturity_date BETWEEN %(first)s AND %(last)s
        WHERE NULLIF(BTRIM(p.underlying_ric), '') IS NOT NULL
          AND (%(name)s::text IS NULL OR p.name = %(name)s)
        ORDER BY p.name, m.maturity_date
        """,
        {"first": first, "last": last, "name": product_name},
        tables=(tables_registry.Products_Table, tables_registry.Maturities_Table),
    )
    gaps: dict[Product, set[Date]] = {}
    for group in rows.partition_by("product_id"):
        dates = set(group["maturity_date"].drop_nulls().to_list())
        if len(dates) < max_maturities:
            product = Product.from_db_row(group.drop("maturity_date").row(0, named=True))
            gaps[product] = dates
    return gaps


def load_maturities(
    provider: LsegDataProvider | None,
    product: Product,
    year: int,
    today: Date,
    existing: set[Date],
    *,
    max_maturities: int = DEFAULT_MAX_MATURITIES,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> list[Maturity]:
    """
    Fill remaining annual slots with listed dates or past US calendar candidates.
    """

    remaining = max_maturities - len(existing)
    if remaining <= 0 or product.underlying_ric is None:
        return []

    if year < today.year:
        if product.underlying_currency != "US Dollar":
            logger.warning(f"{product}: no archived calendar for {year}")
            return []
        monthly = [compute_us_monthly_expiry(year, month) for month in range(1, 13)]
        dates = [day for day in monthly if day not in existing][:remaining]
        logger.info(f"{product}: {len(dates)} unverified US calendar candidates for {year}")
    else:
        if provider is None:
            raise ValueError("A live LSEG provider is required for listed expiries")
        first, last = compute_year_bounds(year)
        dates = provider.select_liquid_expiries(
            product.underlying_ric,
            first,
            last,
            today=today,
            limit=remaining,
            excluded=existing,
            lookback_days=lookback_days,
        )
    return [Maturity(product=product, maturity_date=day) for day in dates]


def save_maturities(
    postgres: PostgresProvider[pl.DataFrame], maturities: Sequence[Maturity]
) -> InsertResult:
    """
    Insert new product and expiry pairs while preserving existing maturity IDs.
    """

    if not maturities:
        return InsertResult(0, [])

    table = tables_registry.Maturities_Table
    rows = pl.DataFrame(
        [
            (str(maturity.maturity_id), str(maturity.product_id), maturity.maturity_date)
            for maturity in maturities
        ],
        schema={"maturity_id": pl.String, "product_id": pl.String, "maturity_date": pl.Date},
        orient="row",
    )
    # The provider isolates rejected rows with savepoints and commits accepted rows.
    result = postgres.insert_dataframe_into_table(
        table,
        rows,
        drop_unknown_columns=False,
        conflict_columns=("product_id", "maturity_date"),
        immutable_columns="maturity_id",
    )
    for rejection in result.rejected_rows:
        maturity = maturities[rejection.position]
        logger.error(
            f"{maturity.product} | {maturity.maturity_date} | insert rejected | {rejection.reason}"
        )
    return result


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Fill annual option maturity gaps from LSEG.")
    parser.add_argument("--product", "--products", help="Exact product name in PostgreSQL")
    parser.add_argument("--year", type=int, default=Date.today().year)
    parser.add_argument(
        "--max-maturities",
        type=int,
        default=DEFAULT_MAX_MATURITIES,
        help="Target per product including existing dates (default: 15)",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Complete calendar days of trading activity to compare (default: 14)",
    )
    args = parser.parse_args()
    if not 1 <= args.year <= 9999:
        parser.error("--year must be between 1 and 9999.")
    if args.max_maturities < 1 or args.lookback_days < 1:
        parser.error("--max-maturities and --lookback-days must be positive.")
    return args


def main() -> None:
    args = parse_args()
    today = Date.today()
    with PostgresProvider(adapter=PolarsAdapter()) as postgres:
        gaps = find_maturity_gaps(postgres, args.year, args.max_maturities, args.product)
        if not gaps:
            logger.info(f"No matching LSEG products below target for {args.year}")
            return

        session = LsegDataProvider() if args.year >= today.year else nullcontext()
        inserted = rejected = failed = unchanged = 0
        with session as provider:
            for index, (product, existing) in enumerate(gaps.items(), start=1):
                label = (
                    f"[{index}/{len(gaps)}] {product} ({product.underlying_ric}) {args.year}"
                )
                logger.info(
                    f"{label} | starting with {len(existing)}/{args.max_maturities} dates"
                )
                try:
                    maturities = load_maturities(
                        provider,
                        product,
                        args.year,
                        today,
                        existing,
                        max_maturities=args.max_maturities,
                        lookback_days=args.lookback_days,
                    )
                    result = save_maturities(postgres, maturities)
                except (LDError, ValueError, TimeoutError) as error:
                    failed += 1
                    logger.error(
                        f"{label} | skipping product | {type(error).__name__}: {error}"
                    )
                    continue
                except Exception:  # noqa: BLE001 - isolate independent catalog work
                    failed += 1
                    logger.exception(f"{label} | unexpected failure, skipping product")
                    continue

                inserted += result.inserted
                rejected += len(result.rejected_rows)
                unchanged += result.inserted == 0
                logger.info(
                    f"{label} | {result.inserted} inserted, {len(result.rejected_rows)} rejected, "
                    f"{len(existing) + result.inserted}/{args.max_maturities} dates"
                )

        logger.info(
            f"{args.year} | {len(gaps)} products processed, {failed} products skipped on error, "
            f"{unchanged} unchanged | {inserted} maturities inserted, {rejected} rejected"
        )


if __name__ == "__main__":
    main()
