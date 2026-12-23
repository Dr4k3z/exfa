from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence

lazy import polars as pl

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model import Product
from exfa.utils import logger


def resolve_products_from_lseg(
    provider: LsegDataProvider[pl.DataFrame], rics: Sequence[str]
) -> list[Product]:
    products = provider.enrich_products(
        [
            Product.from_underlying_ric(ric)
            for ric in dict.fromkeys(name.strip() for name in rics)
        ]
    )
    missing = [
        product.underlying_ric
        for product in products
        if all(
            getattr(product, name) is None
            for name in ("market_venue", "asset_type", "underlying_currency")
        )
    ]
    if missing:
        logger.error(f"LSEG returned no product metadata for {len(missing)} RICs")
    return products


def load_products(rics: Sequence[str]) -> list[Product]:
    """
    Resolve product metadata for the selected RICs.
    """

    products = [
        Product.from_underlying_ric(ric)
        for ric in dict.fromkeys(name.strip() for name in rics)
    ]
    with LsegDataProvider() as provider:
        products = provider.enrich_products(products)

    missing = [
        product.underlying_ric
        for product in products
        if product.market_venue is None
        and product.asset_type is None
        and product.underlying_currency is None
    ]
    if missing:
        raise ValueError(
            f"LSEG returned no product metadata for {len(missing):,} RICs: {missing[:5]}"
        )
    return products


def save_products(
    postgres: PostgresProvider[pl.DataFrame], products: Sequence[Product]
) -> int:
    """
    Upsert products by exact RIC and retain their existing IDs and non-null metadata.
    """

    table = tables_registry.Products_Table
    rows = pl.DataFrame(
        [product.model_dump(mode="json") for product in products],
        schema={name: pl.String for name in Product.model_fields},
    )
    with postgres.connection.transaction():
        result = postgres.insert_dataframe_into_table(
            table,
            rows,
            drop_unknown_columns=False,
            conflict_columns="underlying_ric",
            preserve_null_columns=("market_venue", "asset_type", "underlying_currency"),
            immutable_columns="product_id",
        )
        if result.rejected_rows:
            raise ValueError(
                f"{table.qualified_name}: {len(result.rejected_rows):,} rejected rows "
                f"(first five: {result.rejected_rows[:5]})"
            )
    return result.inserted


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Refresh LSEG product metadata in PostgreSQL.")
    parser.add_argument(
        "--index-components", default="0#.STOXX50E", help="Components of the index"
    )
    parser.add_argument("--rics", nargs="+", default=None, help="Exact LSEG RICs to refresh")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    rics = []
    if args.index_components is not None:
        with LsegDataProvider() as provider:
            rics = provider.get_index_components(index_ric=args.index_components)
    elif args.rics is not None:
        rics = args.rics
    else:
        raise ValueError("Either specify an index or a list of rics")

    products = load_products(rics)
    with PostgresProvider(adapter=PolarsAdapter()) as postgres:
        saved = save_products(postgres, products)
    logger.info(
        f"Upserted {saved:,} products in {tables_registry.Products_Table.qualified_name}"
    )


if __name__ == "__main__":
    main()
