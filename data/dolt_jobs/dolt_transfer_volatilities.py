from __future__ import annotations

import re
import subprocess
from argparse import ArgumentParser, Namespace
from collections.abc import Iterator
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
SCHEMA_FILE = DATA_DIR / "sql" / "dolt_option_schema.sql"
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
    parser.add_argument(
        "--catalog-only",
        action="store_true",
        help="Register contracts from Dolt rows already in PostgreSQL.",
    )
    parser.add_argument(
        "--create-products",
        action="store_true",
        help="Add unmapped Dolt symbols as products by exact name.",
    )
    args = parser.parse_args()
    if not args.catalog_only and not (args.dolt_dir / ".dolt").is_dir():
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


def iter_date_chunks(
    bounds: tuple[Date, Date],
    start_date: Date | None,
    end_date: Date | None,
    chunk_days: int,
) -> Iterator[tuple[Date, Date]]:
    first, last = bounds
    chunk_start = max(first, start_date) if start_date is not None else first
    last = min(last, end_date) if end_date is not None else last
    while chunk_start <= last:
        chunk_end = chunk_start + TimeDelta(
            days=min(chunk_days - 1, (last - chunk_start).days)
        )
        yield chunk_start, chunk_end
        if chunk_end == last:
            break
        chunk_start = chunk_end + TimeDelta(days=1)


def register_dolt_catalog(
    connection: Connection,
    source: PostgresTable,
    start_date: Date,
    end_date: Date,
    *,
    has_options: bool,
    create_products: bool,
) -> None:
    products = tables_registry.Products_Table.identifier
    symbols = tables_registry.ProductSymbols_Table.identifier
    maturities = tables_registry.Maturities_Table.identifier
    instruments = tables_registry.Instruments_Table.identifier
    rows = connection.execute(
        sql.SQL("SELECT DISTINCT act_symbol FROM {} WHERE date BETWEEN %s AND %s").format(
            source.identifier
        ),
        (start_date, end_date),
    )
    source_symbols = sorted(symbol for (symbol,) in rows)
    if not source_symbols:
        return

    if create_products:
        connection.execute(
            sql.SQL("""
                INSERT INTO {} (name)
                SELECT s.symbol
                FROM unnest(%s::text[]) AS s(symbol)
                WHERE NOT EXISTS (
                    SELECT 1 FROM {} AS existing
                    WHERE existing.source = 'dolt' AND existing.symbol = s.symbol COLLATE "C"
                )
                ORDER BY s.symbol
                ON CONFLICT (name) DO NOTHING
            """).format(products, symbols),
            (source_symbols,),
        )

    connection.execute(
        sql.SQL("""
            INSERT INTO {} (source, symbol, product_id)
            SELECT 'dolt', p.name, p.product_id FROM {} AS p
            WHERE p.name COLLATE "C" = ANY(%s::text[])
            ORDER BY p.name
            ON CONFLICT DO NOTHING
        """).format(symbols, products),
        (source_symbols,),
    )
    missing = connection.execute(
        sql.SQL("""
            SELECT value FROM unnest(%s::text[]) AS s(value)
            WHERE NOT EXISTS (
                SELECT 1 FROM {} AS mapped
                WHERE mapped.source = 'dolt' AND mapped.symbol = s.value COLLATE "C"
            )
        """).format(symbols),
        (source_symbols,),
    )
    unmapped = [symbol for (symbol,) in missing]
    if unmapped:
        logger.warning(
            "Dolt %s to %s: %d unmapped symbols in %s, including %s",
            start_date,
            end_date,
            len(unmapped),
            source.base,
            ", ".join(unmapped[:8]),
        )

    added_maturities = connection.execute(
        sql.SQL("""
            INSERT INTO {} (product_id, maturity_date)
            SELECT DISTINCT s.product_id, v.expiration
            FROM {} v
            JOIN {} s ON s.source = 'dolt' AND s.symbol = v.act_symbol
            WHERE v.date BETWEEN %s AND %s
            ORDER BY s.product_id, v.expiration
            ON CONFLICT (product_id, maturity_date) DO NOTHING
        """).format(maturities, source.identifier, symbols),
        (start_date, end_date),
    ).rowcount

    added_instruments = 0
    if has_options:
        added_instruments = connection.execute(
            sql.SQL("""
                INSERT INTO {} (maturity_id, strike, option_type, instrument_name)
                SELECT DISTINCT m.maturity_id, v.strike,
                    CASE v.call_put WHEN 'Call' THEN 'C' WHEN 'Put' THEN 'P' END AS side,
                    p.name || ' ' || to_char(v.expiration, 'YYYY-MM-DD') || ' ' ||
                        trim_scale(v.strike)::text || ' ' || left(v.call_put, 1)
                FROM {} v
                JOIN {} s ON s.source = 'dolt' AND s.symbol = v.act_symbol
                JOIN {} p ON p.product_id = s.product_id
                JOIN {} m ON m.product_id = s.product_id AND m.maturity_date = v.expiration
                WHERE v.date BETWEEN %s AND %s AND v.strike > 0
                    AND v.call_put IN ('Call', 'Put')
                ORDER BY m.maturity_id, v.strike, side
                ON CONFLICT (maturity_id, strike, option_type) DO NOTHING
            """).format(instruments, source.identifier, symbols, products, maturities),
            (start_date, end_date),
        ).rowcount
    logger.info(
        "Dolt %s to %s: catalog added %s maturities and %s instruments",
        start_date,
        end_date,
        f"{added_maturities:,}",
        f"{added_instruments:,}",
    )


def register_existing_catalog(connection: Connection, args: Namespace) -> None:
    for table, _, _ in TRANSFERS:
        with connection.transaction():
            bounds = connection.execute(
                sql.SQL("SELECT min(date), max(date) FROM {}").format(table.identifier)
            ).fetchone()
        if bounds is None or bounds[0] is None:
            continue
        for start, end in iter_date_chunks(
            bounds, args.start_date, args.end_date, args.chunk_days
        ):
            with connection.transaction():
                register_dolt_catalog(
                    connection,
                    table,
                    start,
                    end,
                    has_options=table == tables_registry.DoltVolatility_Table,
                    create_products=args.create_products,
                )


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
    *,
    create_products: bool,
) -> int:
    source = f"`{table.base}` AS OF '{revision}'"
    bounds = find_date_bounds(dolt_dir, source)
    if bounds is None:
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
    for chunk_start, chunk_end in iter_date_chunks(bounds, start_date, end_date, chunk_days):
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
                register_dolt_catalog(
                    connection,
                    stage,
                    chunk_start,
                    chunk_end,
                    has_options=table == tables_registry.DoltVolatility_Table,
                    create_products=create_products,
                )
            transferred += frame.height
            logger.info(
                f"{table.qualified_name} {chunk_start} to {chunk_end}: {frame.height:,} rows"
            )
    with connection.transaction():
        connection.execute(sql.SQL("DROP TABLE {}").format(stage.identifier))
    return transferred


def main() -> None:
    args = parse_args()
    with PostgresProvider() as provider, TemporaryDirectory(prefix="exfa-dolt-") as directory:
        connection = provider.connection
        with connection.transaction():
            connection.execute(SCHEMA_FILE.read_bytes())
        if args.catalog_only:
            register_existing_catalog(connection, args)
            return
        revision = resolve_source_revision(args.dolt_dir)
        logger.info(f"Transferring Dolt commit {revision} from {args.dolt_dir}")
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
                create_products=args.create_products,
            )
            logger.info(f"Processed {rows:,} source rows for {table.qualified_name}")


if __name__ == "__main__":
    main()
