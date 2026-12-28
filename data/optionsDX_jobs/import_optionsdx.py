from __future__ import annotations

import re
from argparse import ArgumentParser
from collections import defaultdict
from collections.abc import Iterator
from csv import reader
from datetime import date as Date
from itertools import batched
from pathlib import Path

import pandas as pd
from psycopg import sql

from exfa.config import tables_registry
from exfa.config.enums import Schema
from exfa.data_model import (
    Instrument,
    Maturity,
    Product,
    RefData,
    ref_data_to_dataframe,
)
from exfa.data_model.utils import ExerciseType, OptionType
from exfa.provider import PostgresProvider
from exfa.utils import logger

BATCH_SIZE = 5_000
PROGRESS_BATCH_INTERVAL = 10
OPTION_FILE_NAME = re.compile(r"(?P<ticker>.+)_eod_\d{6}(?:-[a-z0-9]+)?", re.IGNORECASE)
OPTION_TYPES: tuple[OptionType, ...] = ("C", "P")
REFERENCE_FIELDS = {
    "LAST": "close_price",
    "BID": "bid",
    "ASK": "ask",
    "IV": "implied_volatility",
    "DELTA": "delta",
    "GAMMA": "gamma",
    "VEGA": "vega",
    "THETA": "theta",
    "RHO": "rho",
    "VOLUME": "volume",
}
REQUIRED_COLUMNS = {"QUOTE_DATE", "EXPIRE_DATE", "STRIKE", "C_BID", "C_ASK", "P_BID", "P_ASK"}


def parse_option_quotes(
    path: Path, product: Product, exercise_type: ExerciseType
) -> Iterator[tuple[Instrument, RefData]]:
    """
    Read an OptionsDX EOD CSV or TXT file and validate each populated call and put.
    """

    maturities: dict[Date, Maturity] = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = reader(source, skipinitialspace=True, strict=True)
        columns = [column.strip().strip("[]").strip().upper() for column in next(rows, [])]
        if missing := REQUIRED_COLUMNS.difference(columns):
            raise ValueError(f"{path}: missing OptionsDX columns {sorted(missing)}")
        if len(set(columns)) != len(columns):
            raise ValueError(f"{path}: duplicate OptionsDX columns")

        for values in rows:
            if not values:
                continue
            try:
                row = dict(
                    zip(columns, (value.strip() or None for value in values), strict=True)
                )
                quote_date = Date.fromisoformat(row["QUOTE_DATE"] or "")
                expiry = Date.fromisoformat(row["EXPIRE_DATE"] or "")
                if expiry not in maturities:
                    maturities[expiry] = Maturity(product=product, maturity_date=expiry)

                for option_type in OPTION_TYPES:
                    fields = {
                        field: row.get(f"{option_type}_{suffix}")
                        for suffix, field in REFERENCE_FIELDS.items()
                    }
                    if all(value is None for value in fields.values()):
                        continue

                    # The shared database format stores implied volatility in percent.
                    volatility = fields.pop("implied_volatility")
                    instrument = Instrument.model_validate(
                        {
                            "maturity": maturities[expiry],
                            "strike": row["STRIKE"],
                            "option_type": option_type,
                            "exercise_type": exercise_type,
                            "currency": product.underlying_currency,
                        }
                    )
                    observation = RefData.model_validate(
                        {
                            "date": quote_date,
                            "instrument_id": instrument.instrument_id,
                            "implied_volatility": float(volatility) * 100
                            if volatility is not None
                            else None,
                            **fields,
                        }
                    )
                    yield instrument, observation
            except ValueError as error:
                raise ValueError(f"{path}:{rows.line_num}: {error}") from error


def collect_option_files(paths: list[Path]) -> list[Path]:
    files: set[Path] = set()
    for path in paths:
        # Check access before walking the directory, since rglob can suppress filesystem errors.
        path.stat()
        candidates = path.rglob("*") if path.is_dir() else (path,)
        matched = {
            candidate.resolve()
            for candidate in candidates
            if candidate.suffix.lower() in {".csv", ".txt"} and candidate.is_file()
        }
        if not matched:
            raise ValueError(f"{path}: no OptionsDX CSV or TXT files found")
        files.update(matched)
    return sorted(files)


def group_option_files(files: list[Path], product_name: str | None) -> dict[str, list[Path]]:
    if product_name is not None:
        return {product_name.strip(): files}

    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        match = OPTION_FILE_NAME.fullmatch(path.stem)
        if match is None:
            raise ValueError(
                f"{path}: cannot infer the ticker from the filename. Set --product."
            )
        grouped[match["ticker"].upper()].append(path)
    return dict(grouped)


def resolve_catalog_product(
    provider: PostgresProvider,
    product: Product,
    *,
    create_products: bool,
    infer_product: bool,
) -> Product:
    symbol = product.name.upper()
    ids = provider.find_product_symbols(symbol, Schema.OPTIONS_DX) if infer_product else []
    if not ids:
        ids = provider.find_products(product.name)
    if not ids and product.name != symbol:
        ids = provider.find_products(symbol)
    if not ids:
        if not create_products:
            raise ValueError(f"{product.name}: register the product or pass --create-products")
        provider.insert_dataframe_into_table(
            tables_registry.Products_Table,
            pd.DataFrame([product.to_db_row()], dtype=object),
            drop_unknown_columns=False,
            conflict_columns="name",
            immutable_columns=tuple(product.to_db_row()),
            atomic=True,
        )
        ids = provider.find_products(product.name)

    product_id = ids[0]
    if infer_product:
        provider.insert_dataframe_into_table(
            tables_registry.ProductSymbols_Table,
            pd.DataFrame(
                [(Schema.OPTIONS_DX, symbol, product_id)],
                columns=["source", "symbol", "product_id"],
            ),
            drop_unknown_columns=False,
            conflict_columns=("source", "symbol"),
            immutable_columns="product_id",
            atomic=True,
        )
        if provider.find_product_symbols(symbol, Schema.OPTIONS_DX) != [product_id]:
            raise ValueError(
                f"{symbol}: OptionsDX symbol is already mapped to a different product"
            )
    name = str(provider.get_products(product_id, columns=("name",)).iloc[0, 0])
    return product.model_copy(update={"product_id": product_id, "name": name})


def register_maturities(
    provider: PostgresProvider,
    product: Product,
    expiries: set[Date],
    maturities: dict[Date, Maturity],
) -> int:
    new_expiries = sorted(expiries - maturities.keys())
    if not new_expiries:
        return 0

    candidates = [Maturity(product=product, maturity_date=expiry) for expiry in new_expiries]
    result = provider.insert_dataframe_into_table(
        tables_registry.Maturities_Table,
        pd.DataFrame([maturity.to_db_row() for maturity in candidates], dtype=object),
        drop_unknown_columns=False,
        conflict_columns=("product_id", "maturity_date"),
        immutable_columns="maturity_id",
        atomic=True,
    )
    rows = provider.connection.execute(
        sql.SQL("""
            SELECT maturity_date, maturity_id
            FROM {}
            WHERE product_id = %s AND maturity_date = ANY(%s::date[])
        """).format(tables_registry.Maturities_Table.identifier),
        (product.product_id, new_expiries),
    )
    for expiry, maturity_id in rows:
        maturities[expiry] = Maturity(
            product=product, maturity_date=expiry, maturity_id=maturity_id
        )
    return result.inserted


def upsert_quotes(
    provider: PostgresProvider,
    batch: tuple[tuple[Instrument, RefData], ...],
    maturities: dict[Date, Maturity],
) -> int:
    instruments = {instrument.instrument_id: instrument for instrument, _ in batch}
    candidates = {
        original_id: Instrument(
            maturity=maturities[instrument.maturity.maturity_date],
            strike=instrument.strike,
            option_type=instrument.option_type,
            exercise_type=instrument.exercise_type,
            currency=instrument.currency,
        )
        for original_id, instrument in instruments.items()
    }
    ids = provider.register_instruments(list(candidates.values()))

    frame = ref_data_to_dataframe(
        quote.model_copy(
            update={"instrument_id": ids[candidates[quote.instrument_id].instrument_id]}
        )
        for _, quote in batch
    )
    result = provider.insert_dataframe_into_table(
        tables_registry.OptionsDXReferenceData_Table,
        frame,
        drop_unknown_columns=False,
        conflict_columns=("instrument_id", "date"),
        preserve_null_columns=frame.columns,
        atomic=True,
    )
    return result.inserted


def import_option_files(
    provider: PostgresProvider,
    paths: list[Path],
    product: Product,
    exercise_type: ExerciseType,
    *,
    create_products: bool = False,
    infer_product: bool = False,
) -> int:
    inserted = 0
    maturities: dict[Date, Maturity] = {}
    with provider.connection.transaction():
        product = resolve_catalog_product(
            provider, product, create_products=create_products, infer_product=infer_product
        )
        logger.info("Importing %d OptionsDX file(s) for %s", len(paths), product.name)
        for file_number, path in enumerate(paths, start=1):
            logger.info(
                "%s file %d/%d: reading %s", product.name, file_number, len(paths), path
            )
            file_quotes = 0
            file_maturities = 0
            quotes = parse_option_quotes(path, product, exercise_type)
            batches = batched(quotes, BATCH_SIZE, strict=False)
            for batch_number, batch in enumerate(batches, start=1):
                expiries = {instrument.maturity.maturity_date for instrument, _ in batch}
                file_maturities += register_maturities(provider, product, expiries, maturities)
                file_quotes += upsert_quotes(provider, batch, maturities)
                if batch_number % PROGRESS_BATCH_INTERVAL == 0:
                    logger.info(
                        "%s file %d/%d: processed %s quotes in %d batches",
                        product.name,
                        file_number,
                        len(paths),
                        f"{file_quotes:,}",
                        batch_number,
                    )
            inserted += file_quotes
            logger.info(
                "%s file %d/%d: processed %s quotes and added %s shared maturities",
                product.name,
                file_number,
                len(paths),
                f"{file_quotes:,}",
                f"{file_maturities:,}",
            )
        if not inserted:
            raise ValueError(
                f"{product.name}: no populated option quotes in the selected files"
            )
    return inserted


def main() -> None:
    parser = ArgumentParser(description="Import OptionsDX end-of-day options into PostgreSQL.")
    parser.add_argument(
        "paths", nargs="+", type=Path, help="Extracted folders or CSV/TXT files"
    )
    parser.add_argument(
        "--product",
        help="Catalog product name to use for all files (default: infer each ticker)",
    )
    parser.add_argument(
        "--create-products",
        action="store_true",
        help="Add unknown tickers as catalog products",
    )
    parser.add_argument("--currency", default="USD")
    parser.add_argument("--exercise-type", choices=("A", "E"), default="A")
    args = parser.parse_args()

    logger.info("Scanning %d path(s) for OptionsDX files", len(args.paths))
    file_groups = group_option_files(collect_option_files(args.paths), args.product)
    file_count = sum(map(len, file_groups.values()))
    logger.info("Found %d file(s) across %d product(s)", file_count, len(file_groups))
    currency = args.currency.strip().upper()
    totals: dict[str, int] = {}
    try:
        with PostgresProvider() as provider, provider.connection.transaction():
            for product_name, files in sorted(file_groups.items()):
                product = Product(name=product_name, underlying_currency=currency)
                totals[product_name] = import_option_files(
                    provider,
                    files,
                    product,
                    args.exercise_type,
                    create_products=args.create_products,
                    infer_product=args.product is None,
                )
    except Exception, KeyboardInterrupt:
        logger.error("OptionsDX import stopped before commit was confirmed")
        raise

    logger.info(
        "Committed %s OptionsDX quotes from %d file(s)",
        f"{sum(totals.values()):,}",
        file_count,
    )
    for product_name, inserted in totals.items():
        print(
            f"Upserted {inserted:,} {product_name} option quotes "
            f"from {len(file_groups[product_name])} files."
        )


if __name__ == "__main__":
    main()
