from __future__ import annotations

import re
import subprocess
from argparse import ArgumentParser, Namespace
from csv import DictReader
from datetime import date as Date
from datetime import timedelta as TimeDelta
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import polars as pl
from psycopg import sql

from exfa.config import PostgresTable, tables_registry
from exfa.provider import PostgresProvider
from exfa.utils import logger

if TYPE_CHECKING:
    from psycopg import Connection

DATA_DIR = Path(__file__).resolve().parents[1]
SCHEMA_FILE = DATA_DIR / "dolt_volatilities_schema.sql"
FORWARD_KEYS = ("date", "act_symbol", "expiration")
TRANSFERS = (
    (tables_registry.DoltForwardPrice_Table, FORWARD_KEYS, ("price",)),
    (
        tables_registry.DoltVolatility_Table,
        (*FORWARD_KEYS, "strike", "call_put"),
        ("mid", "bid", "ask"),
    ),
)


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description="Transfer the local Dolt volatilities dataset to PostgreSQL."
    )
    parser.add_argument("--dolt-dir", type=Path, default=DATA_DIR.parent / "volatilities")
    parser.add_argument(
        "--start-date", type=Date.fromisoformat, help="First observation date, inclusive."
    )
    parser.add_argument(
        "--end-date", type=Date.fromisoformat, help="Last observation date, inclusive."
    )
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=7,
        help="Calendar days per Parquet chunk (default: 7).",
    )
    args = parser.parse_args()
    if not (args.dolt_dir / ".dolt").is_dir():
        parser.error(f"No Dolt repository found in {args.dolt_dir}")
    if args.chunk_days < 1:
        parser.error("--chunk-days must be positive")
    if args.start_date and args.end_date and args.start_date > args.end_date:
        parser.error("--start-date must be on or before --end-date")
    return args


def resolve_source_revision(dolt_dir: Path) -> str:
    result = subprocess.run(
        ["dolt", "sql", "-r", "csv", "-q", "SELECT DOLT_HASHOF('HEAD') AS revision"],
        cwd=dolt_dir,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    revision = next(DictReader(result.stdout.splitlines()), {}).get("revision", "")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-v]{32}", revision):
        raise RuntimeError(f"Could not resolve the Dolt HEAD commit in {dolt_dir}")
    return revision


def find_date_bounds(dolt_dir: Path, source: str) -> tuple[Date, Date] | None:
    query = f"""
        SELECT (SELECT date FROM {source} ORDER BY date LIMIT 1) AS first_date,
               (SELECT date FROM {source} ORDER BY date DESC LIMIT 1) AS last_date
    """
    result = subprocess.run(
        ["dolt", "sql", "-r", "csv", "-q", query],
        cwd=dolt_dir,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    row = next(DictReader(result.stdout.splitlines()))
    if row["first_date"]:
        return Date.fromisoformat(row["first_date"]), Date.fromisoformat(row["last_date"])
    return None


def transfer_table(
    connection: Connection,
    dolt_dir: Path,
    revision: str,
    table: PostgresTable,
    keys: tuple[str, ...],
    values: tuple[str, ...],
    start_date: Date | None,
    end_date: Date | None,
    chunk_days: int,
    parquet_path: Path,
) -> int:
    source = f"`{table.base}` AS OF '{revision}'"
    bounds = find_date_bounds(dolt_dir, source)
    if bounds is None:
        return 0
    first_date, last_date = bounds
    chunk_start = max(first_date, start_date) if start_date is not None else first_date
    last_date = min(last_date, end_date) if end_date is not None else last_date
    if chunk_start > last_date:
        return 0

    columns = (*keys, *values)
    projection = ", ".join(f"`{column}`" for column in columns)
    identifiers = sql.SQL(", ").join(map(sql.Identifier, columns))
    key_identifiers = sql.SQL(", ").join(map(sql.Identifier, keys))
    stage = tables_registry.DoltTransferStage_Table
    copy_query = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT CSV, ENCODING 'UTF8')").format(
        stage.identifier, identifiers
    )
    updates = sql.SQL(", ").join(
        sql.SQL("{0} = EXCLUDED.{0}").format(sql.Identifier(value)) for value in values
    )
    current_values = sql.SQL(", ").join(
        sql.SQL("target.{}").format(sql.Identifier(value)) for value in values
    )
    incoming_values = sql.SQL(", ").join(
        sql.SQL("EXCLUDED.{}").format(sql.Identifier(value)) for value in values
    )
    upsert_query = sql.SQL("""
        INSERT INTO {} AS target ({})
        SELECT {} FROM {}
        ORDER BY {}
        ON CONFLICT ({}) DO UPDATE SET {}
        WHERE ({}) IS DISTINCT FROM ({})
    """).format(
        table.identifier,
        identifiers,
        identifiers,
        stage.identifier,
        key_identifiers,
        key_identifiers,
        updates,
        current_values,
        incoming_values,
    )
    with connection.transaction():
        connection.execute(
            sql.SQL("CREATE TEMP TABLE {} (LIKE {}) ON COMMIT DELETE ROWS").format(
                sql.Identifier(stage.base), table.identifier
            )
        )

    transferred = 0
    while chunk_start <= last_date:
        chunk_end = chunk_start + TimeDelta(
            days=min(chunk_days - 1, (last_date - chunk_start).days)
        )
        query = f"""
            SELECT {projection} FROM {source}
            WHERE date BETWEEN '{chunk_start}' AND '{chunk_end}'
        """
        with parquet_path.open("wb") as parquet_file:
            subprocess.run(
                ["dolt", "sql", "-r", "parquet", "-q", query],
                cwd=dolt_dir,
                check=True,
                stdout=parquet_file,
            )
        frame = pl.read_parquet(parquet_path).with_columns(
            pl.col("date", "expiration").cast(pl.Date)
        )
        if not frame.is_empty():
            with BytesIO() as buffer, connection.transaction(), connection.cursor() as cursor:
                frame.write_csv(buffer, include_header=False)
                with cursor.copy(copy_query) as copy:
                    copy.write(buffer.getvalue())
                cursor.execute(upsert_query)
            transferred += frame.height
            logger.info(
                f"{table.qualified_name} {chunk_start} to {chunk_end}: {frame.height:,} rows"
            )
        if chunk_end == last_date:
            break
        chunk_start = chunk_end + TimeDelta(days=1)

    with connection.transaction():
        connection.execute(sql.SQL("DROP TABLE {}").format(stage.identifier))
    return transferred


def main() -> None:
    args = parse_args()
    revision = resolve_source_revision(args.dolt_dir)
    logger.info(f"Transferring Dolt commit {revision} from {args.dolt_dir}")
    with PostgresProvider() as provider, TemporaryDirectory(prefix="exfa-dolt-") as directory:
        connection = provider.connection
        with connection.transaction():
            connection.execute(SCHEMA_FILE.read_bytes())
        for table, keys, values in TRANSFERS:
            rows = transfer_table(
                connection,
                args.dolt_dir,
                revision,
                table,
                keys,
                values,
                args.start_date,
                args.end_date,
                args.chunk_days,
                Path(directory) / "chunk.parquet",
            )
            logger.info(f"Processed {rows:,} source rows for {table.qualified_name}")


if __name__ == "__main__":
    main()
