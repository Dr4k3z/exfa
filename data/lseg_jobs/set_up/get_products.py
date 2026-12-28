from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence

from psycopg import sql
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
    Match existing RICs or claim an unlinked catalog name while retaining its ID.
    """

    if not products:
        return 0

    table = tables_registry.Products_Table.identifier
    query = sql.SQL("""
        INSERT INTO {table} AS existing
            (product_id, name, underlying_ric, asset_type, underlying_currency, market_venue)
        VALUES (
            %(product_id)s,
            COALESCE((SELECT name FROM {table} WHERE underlying_ric = %(underlying_ric)s), %(name)s),
            %(underlying_ric)s, %(asset_type)s, %(underlying_currency)s, %(market_venue)s
        )
        ON CONFLICT (name) DO UPDATE SET
            underlying_ric = COALESCE(EXCLUDED.underlying_ric, existing.underlying_ric),
            asset_type = COALESCE(EXCLUDED.asset_type, existing.asset_type),
            underlying_currency = COALESCE(EXCLUDED.underlying_currency, existing.underlying_currency),
            market_venue = COALESCE(EXCLUDED.market_venue, existing.market_venue)
        WHERE existing.underlying_ric IS NULL OR existing.underlying_ric = EXCLUDED.underlying_ric
    """).format(table=table)
    with postgres.connection.transaction(), postgres.connection.cursor() as cursor:
        cursor.executemany(query, [product.to_db_row() for product in products])
        if cursor.rowcount != len(products):
            raise ValueError("Some product names are already linked to a different LSEG RIC")
        return cursor.rowcount


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Refresh LSEG product metadata in PostgreSQL.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--index-components",
        help="LSEG constituent chain RIC (defaults to 0#.STOXX50E when neither option is given)",
    )
    selection.add_argument("--rics", nargs="+", help="Exact LSEG RICs to refresh")
    args = parser.parse_args()
    if args.index_components is None and args.rics is None:
        args.index_components = "0#.STOXX50E"
    return args


def main() -> None:
    args = parse_args()

    if args.rics is not None:
        rics = args.rics
    else:
        with LsegDataProvider() as provider:
            rics = provider.get_index_components(index_ric=args.index_components)

    products = load_products(rics)
    with PostgresProvider(adapter=PolarsAdapter()) as postgres:
        saved = save_products(postgres, products)
    logger.info(
        f"Upserted {saved:,} products in {tables_registry.Products_Table.qualified_name}"
    )


if __name__ == "__main__":
    main()
