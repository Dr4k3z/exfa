from __future__ import annotations

from argparse import ArgumentParser
from itertools import batched
from pathlib import Path

import pandas as pd

from exfa.config import PostgresTable, tables_registry
from exfa.data_model import DataModel, Instrument, Product, RefData, ref_data_to_dataframe
from exfa.data_model.utils import ExerciseType
from exfa.provider import PostgresProvider
from exfa.provider.optionsDX.parser import parse_option_quotes

BATCH_SIZE = 5_000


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


def upsert_catalog(
    provider: PostgresProvider,
    table: PostgresTable,
    records: list[DataModel],
    key: str,
) -> None:
    rows = (record.to_db_row() for record in records)
    unique = {row[key]: row for row in rows}
    if unique:
        frame = pd.DataFrame(list(unique.values()), dtype=object)
        provider.insert_dataframe_into_table(
            table,
            frame,
            drop_unknown_columns=False,
            conflict_columns=key,
            preserve_null_columns=list(frame.columns),
            atomic=True,
        )


def upsert_quotes(
    provider: PostgresProvider, batch: tuple[tuple[Instrument, RefData], ...]
) -> int:
    instruments, quotes = zip(*batch, strict=True)
    upsert_catalog(
        provider,
        tables_registry.OptionsDXMaturities_Table,
        [instrument.maturity for instrument in instruments],
        "maturity_id",
    )
    upsert_catalog(
        provider,
        tables_registry.OptionsDXInstruments_Table,
        list(instruments),
        "instrument_id",
    )

    frame = ref_data_to_dataframe(quotes)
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
) -> int:
    inserted = 0
    with provider.connection.transaction():
        upsert_catalog(
            provider, tables_registry.OptionsDXProducts_Table, [product], "product_id"
        )
        for path in paths:
            quotes = parse_option_quotes(path, product, exercise_type)
            for batch in batched(quotes, BATCH_SIZE, strict=False):
                inserted += upsert_quotes(provider, batch)
        if not inserted:
            raise ValueError(
                "The selected OptionsDX files contained no populated option quotes"
            )
    return inserted


def main() -> None:
    parser = ArgumentParser(description="Import OptionsDX end-of-day options into PostgreSQL.")
    parser.add_argument(
        "paths", nargs="+", type=Path, help="Extracted folders or CSV/TXT files"
    )
    parser.add_argument("--product", required=True, help="Underlying ticker, for example NVDA")
    parser.add_argument("--currency", default="USD")
    parser.add_argument("--exercise-type", choices=("A", "E"), default="A")
    args = parser.parse_args()

    files = collect_option_files(args.paths)
    product = Product(
        name=args.product.strip().upper(), underlying_currency=args.currency.strip().upper()
    )
    with PostgresProvider() as provider:
        inserted = import_option_files(provider, files, product, args.exercise_type)
    print(f"Upserted {inserted:,} {product.name} option quotes from {len(files)} files.")


if __name__ == "__main__":
    main()
