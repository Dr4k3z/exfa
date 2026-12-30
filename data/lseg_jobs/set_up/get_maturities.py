from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from datetime import date as Date
from itertools import batched
from math import ceil
from typing import cast

import polars as pl

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model import Maturity, Product
from exfa.utils import logger
from exfa.utils.dates import compute_us_monthly_expiry, compute_year_bounds


def load_maturities(products: Sequence[Product], year: int, today: Date) -> list[Maturity]:
    """
    Resolve the monthly option expiries of one year for products with stored RICs.

    Upcoming expiries are kept only if LSEG lists them. Search no longer returns
    expired options, so past expiries come from the calendar, unverified.
    """

    products_by_ric: dict[str, Product] = {}
    for product in products:
        if product.underlying_ric is None:
            logger.warning(f"Skipping product {product.name!r} without an underlying RIC")
            continue
        products_by_ric[product.underlying_ric] = product
    if not products_by_ric:
        return []

    expiries = [compute_us_monthly_expiry(year, month) for month in range(1, 13)]
    if expiries[-1] < today:
        logger.info(f"Generated {len(expiries)} calendar expiries for {year} per product")
        return [
            Maturity(product=product, maturity_date=expiry)
            for product in products_by_ric.values()
            for expiry in expiries
        ]

    with LsegDataProvider() as provider:
        listed = provider.discover_maturity_dates(list(products_by_ric), today, 1)
        optionable = [ric for ric, dates in listed.items() if dates]
        found: dict[str, list[Date]] = {ric: [] for ric in optionable}

        for expiry in expiries:
            if expiry < today:
                for ric in optionable:
                    found[ric].append(expiry)
                continue
            # The first listed expiry on or after this date must be the date itself
            for ric, dates in provider.discover_maturity_dates(optionable, expiry, 1).items():
                if dates == [expiry]:
                    found[ric].append(expiry)
                else:
                    logger.warning(f"{ric}: no listed monthly expiry on {expiry}")

    without_options = [ric for ric in products_by_ric if ric not in found]
    if without_options:
        logger.warning(
            f"LSEG lists no options for {len(without_options):,} products "
            f"(first five RICs: {without_options[:5]})"
        )
    past = sum(expiry < today for expiry in expiries)
    if past and optionable:
        logger.warning(f"{past} expiries in {year} are past and were not verified with LSEG")

    return [
        Maturity(product=products_by_ric[ric], maturity_date=maturity_date)
        for ric, dates in found.items()
        for maturity_date in dates
    ]


def save_maturities(
    postgres: PostgresProvider[pl.DataFrame], maturities: Sequence[Maturity]
) -> int:
    """
    Insert new product and expiry pairs while preserving existing maturity IDs.
    """

    if not maturities:
        return 0

    table = tables_registry.Maturities_Table
    rows = pl.DataFrame(
        [
            (str(maturity.maturity_id), str(maturity.product_id), maturity.maturity_date)
            for maturity in maturities
        ],
        schema={"maturity_id": pl.String, "product_id": pl.String, "maturity_date": pl.Date},
        orient="row",
    )
    with postgres.connection.transaction():
        result = postgres.insert_dataframe_into_table(
            table,
            rows,
            drop_unknown_columns=False,
            conflict_columns=("product_id", "maturity_date"),
            immutable_columns="maturity_id",
        )
        if result.rejected_rows:
            raise ValueError(
                f"{table.qualified_name}: {len(result.rejected_rows):,} rejected rows "
                f"(first five: {result.rejected_rows[:5]})"
            )
    return result.inserted


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Load LSEG option maturity dates into PostgreSQL.")
    parser.add_argument("--products", "--product", help="Exact product name in PostgreSQL")
    parser.add_argument(
        "--year", type=int, default=2027, help="Year of the monthly expiries, e.g. 2027"
    )
    args = parser.parse_args()
    if not 1 <= args.year <= 9999:
        parser.error("--year must be between 1 and 9999.")
    return args


def str_column(frame: pl.DataFrame, name: str) -> list[str]:
    column = frame.get_column(name)
    if column.dtype != pl.String:
        raise TypeError(f"{name}: expected `str`, got {column.dtype}")
    return cast(list[str], column.drop_nulls().to_list())


def find_products_needing_maturities(
    provider: PostgresProvider[pl.DataFrame], *, year: int | None = None
) -> list[str]:
    """
    Find LSEG-linked USD products with fewer than two maturities in the selected year.
    """

    first, last = compute_year_bounds(year) if year is not None else (None, None)
    frame = provider.read_query(
        """
        SELECT p.name
        FROM {} AS p
        LEFT JOIN {} AS m ON m.product_id = p.product_id
            AND (
                %(first)s::date IS NULL
                OR m.maturity_date BETWEEN %(first)s AND %(last)s
            )
        WHERE p.underlying_currency = 'US Dollar'
          AND p.underlying_ric IS NOT NULL
        GROUP BY p.product_id, p.name
        HAVING COUNT(m.maturity_id) < 2
        ORDER BY COUNT(m.maturity_id), p.name
        """,
        {"first": first, "last": last},
        tables=(tables_registry.Products_Table, tables_registry.Maturities_Table),
    )
    return str_column(frame, "name")


def main() -> None:
    args = parse_args()

    with PostgresProvider(adapter=PolarsAdapter()) as postgres:
        product_names = (
            args.products
            if args.products is not None
            else find_products_needing_maturities(postgres, year=args.year)
        )
        product_ids = postgres.find_products(product_names)
        if product_ids == []:
            if args.products is None:
                logger.info(f"No eligible USD catalog products need maturities for {args.year}")
            else:
                logger.warning(f"No stored product named {args.products!r}")
            return

        products = [
            Product.from_db_row(row)
            for row in postgres.get_products(product_ids).iter_rows(named=True)
        ]

        batch_size = 10
        n_batches = ceil(len(products) / batch_size)

        for idx, batch in enumerate(batched(products, batch_size, strict=False), start=1):
            logger.info(
                f"[{idx}/{n_batches}] Fetching maturities for "
                f"{', '.join(product.name for product in batch)}"
            )

            maturities = load_maturities(batch, args.year, Date.today())
            saved = save_maturities(postgres, maturities)

            logger.info(
                f"Inserted {saved:,} new maturities in "
                f"{tables_registry.Maturities_Table.qualified_name} "
                f"from {len(maturities):,} discovered maturities"
            )


if __name__ == "__main__":
    main()
