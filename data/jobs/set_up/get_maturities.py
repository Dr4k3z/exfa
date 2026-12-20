from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from datetime import date as Date

import polars as pl

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model.maturities import Maturity
from exfa.data_model.products import Product
from exfa.utils import logger

DEFAULT_MAX_MATURITIES = 12


def load_maturities(
    products: Sequence[Product], first_expiry: Date, max_maturities: int
) -> list[Maturity]:
    """
    Resolve the nearest option expiries for products with stored RICs.
    """

    products_by_ric: dict[str, Product] = {}
    for product in products:
        if product.underlying_ric is None:
            logger.warning(f"Skipping product {product.name!r} without an underlying RIC")
            continue
        products_by_ric[product.underlying_ric] = product
    if not products_by_ric:
        return []

    with LsegDataProvider() as provider:
        dates_by_ric = provider.discover_maturity_dates(
            list(products_by_ric), first_expiry, max_maturities
        )
    missing = [ric for ric, dates in dates_by_ric.items() if not dates]
    if missing:
        logger.warning(
            f"LSEG returned no option expiries on or after {first_expiry} for "
            f"{len(missing):,} products (first five RICs: {missing[:5]})"
        )
    return [
        Maturity(product=products_by_ric[ric], maturity_date=maturity_date)
        for ric, dates in dates_by_ric.items()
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
    parser.add_argument("--product", help="Exact product name in PostgreSQL, for example AAPL")
    parser.add_argument(
        "--max-maturities",
        type=int,
        default=DEFAULT_MAX_MATURITIES,
        help=f"Maximum distinct maturities per product (default: {DEFAULT_MAX_MATURITIES})",
    )
    args = parser.parse_args()
    if args.max_maturities < 1:
        parser.error("--max-maturities must be positive")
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
        products = [
            Product.model_validate(row)
            for row in postgres.get_products(product_ids).iter_rows(named=True)
        ]
        maturities = load_maturities(products, Date.today(), args.max_maturities)
        saved = save_maturities(postgres, maturities)
    logger.info(
        f"Inserted {saved:,} new maturities in {tables_registry.Maturities_Table.qualified_name} "
        f"from {len(maturities):,} discovered maturities"
    )


if __name__ == "__main__":
    main()
