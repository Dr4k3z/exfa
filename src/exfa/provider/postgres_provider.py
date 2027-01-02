from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date as Date
from itertools import repeat
from types import TracebackType
from typing import LiteralString, NamedTuple, Self, cast, overload
from uuid import UUID

import psycopg
from dotenv import dotenv_values, find_dotenv
from psycopg import sql
from psycopg.abc import Params
lazy import pandas as pd
lazy import polars as pl
lazy import pyarrow as pa

from exfa.config import PostgresTable, tables_registry
from exfa.config.enums import Schema
from exfa.config.vol_surface import (
    MAX_DAYS,
    MAX_MONEYNESS,
    MAX_VOL,
    MIN_DAYS,
    MIN_MONEYNESS,
    MIN_VOL,
)
from exfa.data_model import (
    DataModel,
    EquityFundamental,
    EquityPrice,
    EquityTRBC,
    Instrument,
    Maturity,
    Product,
    RefData,
)
from exfa.utils import log_method, logger
from exfa.utils.dates import compute_year_bounds

from .adapters import Adapter, PandasAdapter

type VolSurfaceSample = tuple[UUID, Date, list[float], list[int], list[float]]

OPTION_REFERENCE_TABLES = {
    Schema.LSEG: tables_registry.LSEG_OptionReferenceData_Table,
    Schema.OPTIONS_DX: tables_registry.OptionsDX_ReferenceData_Table,
    Schema.DOLT: tables_registry.Dolt_ReferenceData_View,
}


@dataclass(frozen=True, slots=True)
class PostgresConfig:
    database: str | None = None
    user: str | None = None
    password: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls) -> PostgresConfig:
        settings = dotenv_values(find_dotenv(usecwd=True))
        return cls(
            database=os.getenv("POSTGRES_DATABASE", settings.get("POSTGRES_DATABASE")),
            user=os.getenv("POSTGRES_USER", settings.get("POSTGRES_USER")),
            password=os.getenv("POSTGRES_PASSWORD", settings.get("POSTGRES_PASSWORD")),
        )


class InsertResult(NamedTuple):
    class RejectedRow(NamedTuple):
        position: int
        reason: str

    inserted: int
    rejected_rows: list[RejectedRow]


class PostgresProvider[T: (pd.DataFrame, pl.DataFrame) = pd.DataFrame]:
    type Query = LiteralString | sql.SQL | sql.Composed

    @overload
    def __init__(
        self: PostgresProvider[pd.DataFrame],
        config: PostgresConfig | None = None,
        adapter: None = None,
        verbose: bool = False,
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: PostgresConfig | None = None,
        *,
        adapter: Adapter[T],
        verbose: bool = False,
    ) -> None: ...

    def __init__(
        self,
        config: PostgresConfig | None = None,
        adapter: Adapter[T] | None = None,
        verbose: bool = False,
    ) -> None:
        self._config = config if config is not None else PostgresConfig.from_env()
        self._connection: psycopg.Connection | None = None
        self._adapter = adapter if adapter is not None else cast(Adapter[T], PandasAdapter())
        self._verbose = verbose

    def __enter__(self) -> PostgresProvider[T]:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close(exc_type, exc_value, traceback)

    @property
    def connection(self) -> psycopg.Connection:
        if self._connection is None:
            raise RuntimeError("Use the provider as a context manager or call open().")
        return self._connection

    @property
    def verbose(self) -> bool:
        return self._verbose

    @log_method
    def open(self) -> Self:
        if self._connection is None:
            self._connection = psycopg.connect(
                dbname=self._config.database,
                user=self._config.user,
                password=self._config.password,
            )
        return self

    @log_method
    def close(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @staticmethod
    def _check_table_exists(cur: psycopg.Cursor, table: PostgresTable) -> None:
        cur.execute(
            """
            SELECT 1
            FROM information_schema.tables
            WHERE table_schema = %s
            AND table_name = %s
            AND table_type = 'BASE TABLE'
            """,
            (table.schema, table.base),
        )

        if cur.fetchone() is None:
            raise ValueError(f"Table {table.qualified_name} not found")

    @staticmethod
    def _check_columns_match(
        cur: psycopg.Cursor,
        table: PostgresTable,
        columns: list[str],
        drop_unknown_columns: bool,
    ) -> list[str]:
        cur.execute(
            """
            SELECT
                column_name,
                is_nullable,
                column_default,
                is_identity,
                is_generated,
                identity_generation
            FROM information_schema.columns
            WHERE table_schema = %s
            AND table_name = %s
            """,
            (table.schema, table.base),
        )

        metadata = {
            name: (nullable, default, identity, generated, identity_mode)
            for name, nullable, default, identity, generated, identity_mode in cur.fetchall()
        }

        unknown = set(columns) - metadata.keys()

        if unknown and not drop_unknown_columns:
            raise ValueError(f"Unknown columns: {sorted(unknown)}")
        elif unknown:
            logger.warning(f"Dropped the following columns: {unknown}")

        columns = [name for name in columns if name in metadata]

        missing = [
            name
            for name, (nullable, default, identity, generated, _) in metadata.items()
            if name not in columns
            and nullable == "NO"
            and default is None
            and identity != "YES"
            and generated != "ALWAYS"
        ]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        readonly = [
            name
            for name in columns
            if metadata[name][3] == "ALWAYS" or metadata[name][4] == "ALWAYS"
        ]

        if readonly:
            raise ValueError(f"Cannot insert generated columns: {readonly}")

        return columns

    @staticmethod
    def build_projection(
        model: type[DataModel],
        columns: Sequence[str] | None = None,
    ) -> sql.Composed:
        fields = model.database_fields()
        selected = list(fields) if columns is None else list(columns)

        if not selected:
            raise ValueError("At least one column must be selected")

        if unknown := set(selected) - set(fields):
            raise ValueError(f"Unknown columns: {sorted(unknown)}")

        if len(set(selected)) != len(selected):
            raise ValueError("Duplicate column names are not allowed")

        return sql.SQL(", ").join(map(sql.Identifier, selected))

    @staticmethod
    def normalize_filter[V](values: V | Sequence[V] | None, scalar_type: type[V]) -> list[V] | None:
        if values is None:
            return None
        if isinstance(values, scalar_type):
            return [values]
        if isinstance(values, Sequence):
            return list(values)
        raise TypeError("Expected a scalar or a sequence")

    @log_method
    def insert_dataframe_into_table(
        self,
        table: PostgresTable,
        df: pd.DataFrame | pl.DataFrame,
        drop_unknown_columns: bool = True,
        conflict_columns: str | Sequence[str] = (),
        preserve_null_columns: str | Sequence[str] = (),
        immutable_columns: str | Sequence[str] = (),
        *,
        atomic: bool = False,
        use_copy: bool = False,
    ) -> InsertResult:
        """
        Write dataframe rows and report rejected rows by zero-based position.
        Immutable columns are inserted once and excluded from conflict updates.
        Atomic writes execute as a batch and roll back if any row fails.
        For bulk writes, stage the selected columns with COPY before merging.
        """

        inserted = 0
        rejected: list[InsertResult.RejectedRow] = []
        keys = (conflict_columns,) if isinstance(conflict_columns, str) else tuple(conflict_columns)
        preserve_nulls = (
            {preserve_null_columns}
            if isinstance(preserve_null_columns, str)
            else set(preserve_null_columns)
        )
        immutable = (
            {immutable_columns} if isinstance(immutable_columns, str) else set(immutable_columns)
        )
        conn = self.connection
        with conn.transaction(), conn.cursor() as cur:
            self._check_table_exists(cur, table)
            columns = self._check_columns_match(
                cur, table, list(df.columns), drop_unknown_columns=drop_unknown_columns
            )
            missing_keys = set(keys) - set(columns)
            if missing_keys:
                raise ValueError(
                    f"Conflict columns must be present in the insert: {sorted(missing_keys)}"
                )

            target: sql.Composable = table.identifier
            if keys:
                target = sql.SQL("{} AS existing_row").format(target)
            if columns:
                query = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
                    target,
                    sql.SQL(", ").join(map(sql.Identifier, columns)),
                    sql.SQL(", ").join(sql.Placeholder() for _ in columns),
                )
                if isinstance(df, pd.DataFrame):
                    selected = df.loc[:, columns]
                    normalized = selected.astype(object).where(selected.notna(), None)
                    rows = normalized.itertuples(index=False, name=None)
                else:
                    rows = df.select(columns).iter_rows()
            else:
                query = sql.SQL("INSERT INTO {} DEFAULT VALUES").format(target)
                rows = repeat((), len(df))

            stage = tables_registry.BulkUpsertStage_Table.identifier
            if use_copy:
                if not columns or not atomic:
                    raise ValueError("COPY requires an atomic write with selected columns")
                projection = sql.SQL(", ").join(map(sql.Identifier, columns))
                cur.execute(
                    sql.SQL(
                        "CREATE TEMP TABLE {} ON COMMIT DROP AS SELECT {} FROM {} WITH NO DATA"
                    ).format(stage, projection, table.identifier)
                )
                with cur.copy(sql.SQL("COPY {} FROM STDIN").format(stage)) as copy:
                    for row in rows:
                        copy.write_row(row)
                query = sql.SQL("INSERT INTO {} ({}) SELECT * FROM {}").format(
                    target, projection, stage
                )

            if keys:
                query += sql.SQL(" ON CONFLICT ({})").format(
                    sql.SQL(", ").join(map(sql.Identifier, keys))
                )
                assignments = []
                for column in columns:
                    if column in keys or column in immutable:
                        continue
                    identifier = sql.Identifier(column)
                    incoming = sql.SQL("EXCLUDED.{}").format(identifier)
                    if column in preserve_nulls:
                        incoming = sql.SQL("COALESCE({}, existing_row.{})").format(
                            incoming, identifier
                        )
                    assignments.append(sql.SQL("{} = {}").format(identifier, incoming))
                if assignments:
                    query += sql.SQL(" DO UPDATE SET {}").format(sql.SQL(", ").join(assignments))
                else:
                    query += sql.SQL(" DO NOTHING")

            if use_copy:
                cur.execute(query)
                count = cur.rowcount
                cur.execute(sql.SQL("DROP TABLE {}").format(stage))
                return InsertResult(count, [])
            if atomic:
                cur.executemany(query, rows)
                return InsertResult(cur.rowcount, [])

            for position, row in enumerate(rows):
                try:
                    with conn.transaction():
                        cur.execute(query, row)
                except (psycopg.DataError, psycopg.IntegrityError) as exc:
                    reason = exc.diag.message_primary or str(exc)
                    rejected.append(InsertResult.RejectedRow(position, reason))
                else:
                    inserted += cur.rowcount

        return InsertResult(inserted, rejected)

    def bulk_upsert_dataframe(
        self,
        table: PostgresTable,
        df: pl.DataFrame,
        conflict_columns: Sequence[str],
        *,
        preserve_null_columns: Sequence[str] = (),
        immutable_columns: Sequence[str] = (),
    ) -> InsertResult:
        """
        Merge a frame atomically, isolating bad rows only after a failed batch.
        """

        def write(batch: pl.DataFrame, atomic: bool) -> InsertResult:
            return self.insert_dataframe_into_table(
                table,
                batch,
                drop_unknown_columns=False,
                conflict_columns=conflict_columns,
                preserve_null_columns=preserve_null_columns,
                immutable_columns=immutable_columns,
                atomic=atomic,
                use_copy=atomic and batch.height >= 1000,
            )

        with self.connection.transaction():
            try:
                return write(df, True)
            except (
                psycopg.DataError,
                psycopg.IntegrityError,
                psycopg.errors.CardinalityViolation,
            ):
                # The nested transaction has rolled back, including any staging table.
                return write(df, False)

    def find_reference_windows(
        self,
        start_date: Date,
        end_date: Date,
        *,
        product: str | None = None,
        maturity_date: Date | None = None,
        rics: str | Sequence[str] | None = None,
        refresh: bool = False,
    ) -> list[tuple[UUID, str, Date, Date]]:
        """
        Find inclusive gaps in successfully fetched history, capped at expiry.
        """

        if end_date < start_date:
            raise ValueError("End date must be on or after start date")

        query = sql.SQL("""
            SELECT i.instrument_id, i.lseg_ric, lower(gap), upper(gap) - 1
            FROM {} p JOIN {} m USING (product_id) JOIN {} i USING (maturity_id)
            LEFT JOIN {} c USING (instrument_id, lseg_ric)
            CROSS JOIN LATERAL unnest(
                datemultirange(daterange(%(start)s,
                    greatest(%(start)s, least(%(end)s, m.maturity_date)), '[]'))
                - CASE WHEN %(refresh)s THEN datemultirange()
                       ELSE coalesce(c.periods, datemultirange()) END
            ) AS windows(gap)
            WHERE m.maturity_date >= %(start)s
              AND (%(maturity)s::date IS NULL OR m.maturity_date = %(maturity)s)
              AND CASE WHEN %(product)s::text IS NULL THEN p.underlying_currency = 'US Dollar'
                       ELSE p.name = %(product)s END
              AND nullif(btrim(i.lseg_ric), '') IS NOT NULL
              AND (%(rics)s::text[] IS NULL OR i.lseg_ric = ANY(%(rics)s))
            ORDER BY p.name, m.maturity_date, i.instrument_id, lower(gap)
        """).format(
            tables_registry.Products_Table.identifier,
            tables_registry.Maturities_Table.identifier,
            tables_registry.Instruments_Table.identifier,
            tables_registry.OptionCoverage_Table.identifier,
        )
        with self.connection.transaction(), self.connection.cursor() as cursor:
            cursor.execute(
                query,
                {
                    "start": start_date,
                    "end": end_date,
                    "refresh": refresh,
                    "product": product,
                    "maturity": maturity_date,
                    "rics": self.normalize_filter(rics, str),
                },
            )
            return [(key, ric, first, last) for key, ric, first, last in cursor]

    def save_reference_batch(
        self, frame: pl.DataFrame, windows: Sequence[tuple[UUID, str, Date, Date]]
    ) -> InsertResult:
        """
        Commit observations and completed intervals together, leaving rejected windows retryable.
        """

        query = sql.SQL("""
            INSERT INTO {} AS existing (instrument_id, lseg_ric, periods)
            VALUES (%s, %s, datemultirange(daterange(%s, %s, '[]')))
            ON CONFLICT (instrument_id, lseg_ric) DO UPDATE
            SET periods = existing.periods + EXCLUDED.periods
        """).format(tables_registry.OptionCoverage_Table.identifier)
        with self.connection.transaction(), self.connection.cursor() as cursor:
            result = (
                self.bulk_upsert_dataframe(
                    tables_registry.LSEG_OptionReferenceData_Table,
                    frame,
                    ("instrument_id", "date"),
                    preserve_null_columns=frame.columns,
                )
                if frame.height
                else InsertResult(0, [])
            )
            rejected = {frame["instrument_id"][row.position] for row in result.rejected_rows}
            cursor.executemany(query, (w for w in windows if str(w[0]) not in rejected))
            return result

    def read_query(
        self,
        query: LiteralString | sql.SQL | sql.Composed,
        params: Params | None = None,
        tables: Sequence[PostgresTable] = (),
        index: Sequence[str] = (),
    ) -> T:
        """
        Read a row-returning query through PyArrow and the
        configured dataframe adapter.

        PostgreSQL UUIDs are represented as Arrow strings.
        """

        if tables:
            if isinstance(query, str):
                query = sql.SQL(cast(LiteralString, query))

            if not isinstance(query, sql.SQL):
                raise TypeError("Table placeholders require a SQL template")

            query = query.format(*(sql.Identifier(table.schema, table.base) for table in tables))

        connection = self.connection

        with connection.transaction(), connection.cursor() as cursor:
            cursor.execute(query, params)

            if cursor.description is None:
                raise ValueError("The query must return columns")

            description = cursor.description
            names = [column.name for column in description]

            if len(set(names)) != len(names):
                raise ValueError("The query must return unique column names")

            rows = cursor.fetchall()

        arrow_types: dict[str, pa.DataType] = {
            "text": pa.string(),
            "varchar": pa.string(),
            "bpchar": pa.string(),
            "uuid": pa.string(),
            "date": pa.date32(),
            "int2": pa.int16(),
            "int4": pa.int32(),
            "int8": pa.int64(),
            "float4": pa.float32(),
            "float8": pa.float64(),
            "bool": pa.bool_(),
            "bytea": pa.binary(),
        }

        arrays: list[pa.Array] = []
        columns = list(zip(*rows, strict=True)) if rows else [()] * len(names)

        for column, values in zip(description, columns, strict=True):
            pg_type = connection.adapters.types.get(column.type_code)
            type_name = pg_type.name if pg_type is not None else None
            arrow_type = arrow_types.get(type_name) if type_name is not None else None

            if type_name == "uuid":
                values = tuple(str(value) if value is not None else None for value in values)

            try:
                array = pa.array(values, type=arrow_type)

            except (pa.ArrowException, OverflowError) as exc:
                raise ValueError(
                    f"Cannot convert PostgreSQL result column "
                    f"{column.name!r} to Arrow. "
                    "Cast the column to a supported type in the query."
                ) from exc

            if pa.types.is_decimal256(array.type):
                raise ValueError(
                    f"PostgreSQL result column {column.name!r} exceeds "
                    "Arrow Decimal128 precision. "
                    "Cast the column to text to preserve its exact value."
                )

            arrays.append(array)

        table = pa.Table.from_arrays(arrays, names=names)

        return self._adapter.shape_arrow_data(table, index=index)

    def _find_catalog_ids(
        self,
        query: Query,
        params: Params | None = None,
    ) -> list[UUID]:
        connection = self.connection

        with connection.transaction(), connection.cursor() as cursor:
            cursor.execute(query, params)
            return [identifier for (identifier,) in cursor.fetchall()]

    @log_method
    def get_equity_trbc(
        self,
        product_ids: UUID | Sequence[UUID] | None = None,
        columns: Sequence[str] | None = None,
    ) -> T:
        query = sql.SQL("""
            SELECT {}
            FROM {}
            WHERE (
                %(ids)s::UUID[] IS NULL
                OR product_id = ANY(%(ids)s::UUID[])
            )
            ORDER BY product_id
        """).format(
            self.build_projection(EquityTRBC, columns),
            tables_registry.LSEG_EquityTRBC_Table.identifier,
        )
        return self.read_query(query, {"ids": PostgresProvider.normalize_filter(product_ids, UUID)})

    @log_method
    def get_value_fundamentals(
        self,
        product_ids: UUID | Sequence[UUID] | None = None,
        start_date: Date | None = None,
        end_date: Date | None = None,
        columns: Sequence[str] | None = None,
    ) -> T:
        """
        Read historical fundamentals, including shares outstanding, for an inclusive date range.
        """

        query = sql.SQL("""
            SELECT {}
            FROM {}
            WHERE (
                %(ids)s::uuid[] IS NULL
                OR product_id = ANY(%(ids)s::uuid[])
            )
            AND (
                %(start_date)s::date IS NULL
                OR date >= %(start_date)s::date
            )
            AND (
                %(end_date)s::date IS NULL
                OR date <= %(end_date)s::date
            )
            ORDER BY date, product_id
        """).format(
            self.build_projection(EquityFundamental, columns),
            tables_registry.LSEG_EquityFundamentals_Table.identifier,
        )

        params = {
            "ids": PostgresProvider.normalize_filter(product_ids, UUID),
            "start_date": start_date,
            "end_date": end_date,
        }

        return self.read_query(query, params)

    @log_method
    def get_reference_underlying_prices(
        self,
        product_ids: UUID | Sequence[UUID] | None = None,
        start_date: Date | None = None,
        end_date: Date | None = None,
        columns: Sequence[str] | None = None,
    ) -> T:
        """
        Read historical market prices for the selected assets and inclusive date range.
        """

        query = sql.SQL("""
            SELECT {}
            FROM {}
            WHERE (
                %(ids)s::uuid[] IS NULL
                OR product_id = ANY(%(ids)s::uuid[])
            )
            AND (
                %(start_date)s::date IS NULL
                OR date >= %(start_date)s::date
            )
            AND (
                %(end_date)s::date IS NULL
                OR date <= %(end_date)s::date
            )
            ORDER BY date, product_id
        """).format(
            self.build_projection(EquityPrice, columns),
            tables_registry.LSEG_EquityPrices_Table.identifier,
        )

        params = {
            "ids": PostgresProvider.normalize_filter(product_ids, UUID),
            "start_date": start_date,
            "end_date": end_date,
        }

        return self.read_query(query, params)

    @log_method
    def find_products(self, product_names: str | Sequence[str] | None = None) -> list[UUID]:
        """
        Find product IDs by exact product name.
        """

        query = sql.SQL("""
            SELECT product_id
            FROM {}
            WHERE (
                %(names)s::text[] IS NULL
                OR name = ANY(%(names)s::text[])
            )
            ORDER BY name
        """).format(
            tables_registry.Products_Table.identifier,
        )

        names = PostgresProvider.normalize_filter(product_names, str)
        params = {"names": ([name.strip() for name in names] if names is not None else None)}

        return self._find_catalog_ids(query, params)

    @log_method
    def find_product_symbols(self, symbols: str | Sequence[str], schema: Schema) -> list[UUID]:
        """
        Find catalog product IDs by their exact source symbols.
        """

        query = sql.SQL("""
            SELECT DISTINCT product_id
            FROM {}
            WHERE source = %(source)s AND symbol = ANY(%(symbols)s::text[])
            ORDER BY product_id
        """).format(tables_registry.LSEG_ProductSymbols_Table.identifier)
        names = self.normalize_filter(symbols, str)
        return self._find_catalog_ids(
            query, {"source": schema, "symbols": [name.strip() for name in names or ()]}
        )

    @log_method
    def get_products(
        self,
        product_ids: UUID | Sequence[UUID] | None = None,
        columns: Sequence[str] | None = None,
    ) -> T:
        """
        Read products from the catalog.
        """

        query = sql.SQL("""
            SELECT {}
            FROM {}
            WHERE (
                %(ids)s::uuid[] IS NULL
                OR product_id = ANY(%(ids)s::uuid[])
            )
            ORDER BY name
        """).format(
            self.build_projection(Product, columns),
            tables_registry.Products_Table.identifier,
        )

        return self.read_query(
            query,
            {"ids": PostgresProvider.normalize_filter(product_ids, UUID)},
        )

    @log_method
    def find_maturities(
        self,
        product_ids: UUID | Sequence[UUID] | None = None,
        min_maturity_date: Date | None = None,
        max_maturity_date: Date | None = None,
    ) -> list[UUID]:
        """
        Find maturity IDs for the selected products and inclusive expiry range.
        """

        if (
            min_maturity_date is not None
            and max_maturity_date is not None
            and min_maturity_date > max_maturity_date
        ):
            raise ValueError("Minimum maturity date must be on or before maximum maturity date")

        query = sql.SQL("""
            SELECT maturity_id
            FROM {}
            WHERE (%(ids)s::uuid[] IS NULL OR product_id = ANY(%(ids)s))
              AND (%(first)s::date IS NULL OR maturity_date >= %(first)s)
              AND (%(last)s::date IS NULL OR maturity_date <= %(last)s)
            ORDER BY product_id, maturity_date 
        """).format(tables_registry.Maturities_Table.identifier)

        params = {
            "ids": PostgresProvider.normalize_filter(product_ids, UUID),
            "first": min_maturity_date,
            "last": max_maturity_date,
        }
        return self._find_catalog_ids(query, params)

    @log_method
    def get_maturities(
        self,
        maturity_ids: UUID | Sequence[UUID] | None = None,
        columns: Sequence[str] | None = None,
        *,
        year: int | None = None,
    ) -> T:
        """
        Read maturities by ID and calendar year.
        """

        query = sql.SQL("""
            SELECT 
                {}
            FROM {}
            WHERE (%(ids)s::uuid[] IS NULL OR maturity_id = ANY(%(ids)s::uuid[]))
              AND (
                  %(first)s::date IS NULL
                  OR maturity_date BETWEEN %(first)s AND %(last)s
              )
            ORDER BY product_id, maturity_date
        """).format(
            self.build_projection(Maturity, columns),
            tables_registry.Maturities_Table.identifier,
        )

        first, last = compute_year_bounds(year) if year is not None else (None, None)
        params = {
            "ids": PostgresProvider.normalize_filter(maturity_ids, UUID),
            "first": first,
            "last": last,
        }
        return self.read_query(query, params)

    @log_method
    def find_instruments(
        self,
        instrument_names: str | Sequence[str] | None = None,
    ) -> list[UUID]:
        """
        Find catalog instrument IDs by exact canonical contract name.
        """

        names = self.normalize_filter(instrument_names, str)
        query = sql.SQL("""
            SELECT instrument_id
            FROM {}
            WHERE (
                %(names)s::text[] IS NULL
                OR instrument_name = ANY(%(names)s::text[])
            )
            ORDER BY instrument_name, instrument_id
        """).format(tables_registry.Instruments_Table.identifier)

        params = {"names": [name.strip() for name in names] if names is not None else None}
        return self._find_catalog_ids(query, params)

    @staticmethod
    def resolve_option_reference_table(schema: Schema) -> PostgresTable:
        if schema not in OPTION_REFERENCE_TABLES:
            raise NotImplementedError(f"Option data is unavailable for schema {schema}")
        return OPTION_REFERENCE_TABLES[schema]

    def register_instruments(self, instruments: Sequence[Instrument]) -> dict[UUID, UUID]:
        """
        Insert standard contracts and resolve candidate IDs to their stored catalog IDs.
        """

        candidates = sorted(
            {
                (item.maturity_id, item.strike, item.option_type): item for item in instruments
            }.values(),
            key=lambda item: (item.maturity_id, item.strike, item.option_type),
        )
        if not candidates:
            return {}

        table = tables_registry.Instruments_Table.identifier
        write_query = sql.SQL("""
            INSERT INTO {} AS existing
                (instrument_id, maturity_id, instrument_name, strike, option_type, exercise_type, currency)
            VALUES
                (%(instrument_id)s, %(maturity_id)s, %(instrument_name)s, %(strike)s,
                 %(option_type)s, %(exercise_type)s, %(currency)s)
            ON CONFLICT (maturity_id, strike, option_type) DO UPDATE SET
                exercise_type = COALESCE(existing.exercise_type, EXCLUDED.exercise_type),
                currency = COALESCE(existing.currency, EXCLUDED.currency)
            WHERE (existing.exercise_type IS NULL AND EXCLUDED.exercise_type IS NOT NULL)
               OR (existing.currency IS NULL AND EXCLUDED.currency IS NOT NULL)
        """).format(table)
        lookup_query = sql.SQL("""
            SELECT candidate.id, i.instrument_id
            FROM unnest(%s::uuid[], %s::uuid[], %s::numeric[], %s::bpchar[])
                AS candidate(id, maturity_id, strike, option_type)
            JOIN {} AS i USING (maturity_id, strike, option_type)
        """).format(table)
        with self.connection.transaction(), self.connection.cursor() as cursor:
            cursor.executemany(write_query, [item.to_db_row() for item in candidates])
            cursor.execute(
                lookup_query,
                (
                    [item.instrument_id for item in instruments],
                    [item.maturity_id for item in instruments],
                    [item.strike for item in instruments],
                    [item.option_type for item in instruments],
                ),
            )
            return {candidate_id: stored_id for candidate_id, stored_id in cursor.fetchall()}

    @log_method
    def get_instruments(
        self,
        instrument_ids: UUID | Sequence[UUID] | None = None,
        maturity_ids: UUID | Sequence[UUID] | None = None,
        columns: Sequence[str] | None = None,
        *,
        year: int | None = None,
    ) -> T:
        """
        Read instruments by ID, maturity ID, and maturity calendar year.
        """

        query = sql.SQL("""
            SELECT {}
            FROM {}
            WHERE (
                %(ids)s::uuid[] IS NULL
                OR instrument_id = ANY(%(ids)s::uuid[])
            )
            AND (
                %(maturities)s::uuid[] IS NULL
                OR maturity_id = ANY(%(maturities)s::uuid[])
            )
            AND (
                %(first)s::date IS NULL
                OR maturity_id IN (
                    SELECT maturity_id
                    FROM {}
                    WHERE maturity_date BETWEEN %(first)s AND %(last)s
                )
            )
            ORDER BY maturity_id, strike, option_type
        """).format(
            self.build_projection(Instrument, columns),
            tables_registry.Instruments_Table.identifier,
            tables_registry.Maturities_Table.identifier,
        )

        first, last = compute_year_bounds(year) if year is not None else (None, None)
        params = {
            "ids": PostgresProvider.normalize_filter(instrument_ids, UUID),
            "maturities": PostgresProvider.normalize_filter(maturity_ids, UUID),
            "first": first,
            "last": last,
        }

        return self.read_query(query, params)

    @log_method
    def get_lseg_ref_data_coverage(
        self,
        product_names: str | Sequence[str] | None = None,
        summary: bool = False,
    ) -> T:
        """
        Return observed date ranges and longest runs per catalog maturity.
        Weekday runs skip weekends but do not account for exchange holidays.
        Set summary=True for counts per product, including products without maturities.
        """

        view = (
            tables_registry.LSEG_RefDataProductCoverage_View
            if summary
            else tables_registry.LSEG_RefDataMaturityCoverage_View
        )
        order = sql.SQL("product_name") if summary else sql.SQL("product_name, maturity_date")
        query = sql.SQL("""
            SELECT *
            FROM {}
            WHERE %(names)s::text[] IS NULL OR product_name = ANY(%(names)s::text[])
            ORDER BY {}
        """).format(view.identifier, order)
        return self.read_query(query, {"names": self.normalize_filter(product_names, str)})

    @log_method
    def get_reference_data(
        self,
        instrument_ids: UUID | Sequence[UUID],
        ref_date: Date,
        columns: Sequence[str] | None = None,
        schema: Schema = Schema.LSEG,
    ) -> T:
        """
        Read option observations for the selected instruments, date, and source.

        Instrument IDs come from the shared catalog. Reference fields absent
        from the selected source are returned as nulls.
        """

        projection = self.build_projection(RefData, columns)
        source = self.resolve_option_reference_table(schema)

        query = sql.SQL("""
            SELECT {}
            FROM {}
            WHERE instrument_id = ANY(%(ids)s::uuid[])
            AND date = %(ref_date)s
            ORDER BY instrument_id
        """).format(projection, source.identifier)

        params = {
            "ids": self.normalize_filter(instrument_ids, UUID),
            "ref_date": ref_date,
        }

        return self.read_query(query, params)

    @log_method
    def request_vol_surface_samples(
        self,
        product_ids: UUID | Sequence[UUID],
        dates: Sequence[Date],
        schema: Schema = Schema.LSEG,
        *,
        use_forwards: bool = False,
    ) -> list[VolSurfaceSample]:
        """
        Return aligned arrays per product and session for the surface regressions.
        Catalog keys make each strike, side and expiry unique within a session.
        """

        # Dolt's view hides the symbol behind an instrument join. Bind both
        # leading index keys before looking up catalog instruments instead.
        if schema == Schema.DOLT:
            source = sql.SQL("""
                FROM {symbols} s
                CROSS JOIN unnest(%(dates)s::date[]) AS sessions(day)
                CROSS JOIN LATERAL (
                    SELECT v.date, v.act_symbol, v.expiration, v.strike, v.call_put,
                           100.0 * v.mid::float8 AS implied_volatility
                    FROM {vols} v
                    WHERE v.date = sessions.day AND v.act_symbol = s.symbol
                      AND v.expiration BETWEEN sessions.day + %(min_days)s AND sessions.day + %(max_days)s
                    OFFSET 0
                ) r
                JOIN {maturities} m ON m.product_id = s.product_id
                    AND m.maturity_date = r.expiration
                JOIN {instruments} i ON i.maturity_id = m.maturity_id
                    AND i.strike = r.strike
                    AND r.call_put = CASE i.option_type WHEN 'C' THEN 'Call' WHEN 'P' THEN 'Put' END
                    AND s.source = 'dolt'
            """).format(
                symbols=tables_registry.LSEG_ProductSymbols_Table.identifier,
                vols=tables_registry.Dolt_Volatility_Table.identifier,
                maturities=tables_registry.Maturities_Table.identifier,
                instruments=tables_registry.Instruments_Table.identifier,
            )
        else:
            source = sql.SQL("""
                FROM {quotes} r
                JOIN {instruments} i ON i.instrument_id = r.instrument_id
                JOIN {maturities} m ON m.maturity_id = i.maturity_id
            """).format(
                quotes=self.resolve_option_reference_table(schema).identifier,
                instruments=tables_registry.Instruments_Table.identifier,
                maturities=tables_registry.Maturities_Table.identifier,
            )

        if use_forwards:
            if schema != Schema.DOLT:
                raise ValueError("Forward prices are only available for Dolt")
            prices = sql.SQL("JOIN {} p USING (date, act_symbol, expiration)").format(
                tables_registry.Dolt_ForwardPrice_Table.identifier
            )
            price = sql.SQL("p.price::float8")
        else:
            prices = sql.SQL(
                "JOIN {} p ON p.product_id = m.product_id AND p.date = r.date"
            ).format(tables_registry.LSEG_EquityPrices_Table.identifier)
            price = sql.SQL("p.close")

        # Keep the grid's row-major order for reproducible standardization and rank tests.
        query = sql.SQL("""
            SELECT product_id, date, array_agg(moneyness) AS moneyness,
                   array_agg(days) AS days, array_agg(vol) AS vol
            FROM (
                SELECT m.product_id, r.date, {price} / i.strike::float8 AS moneyness,
                       m.maturity_date - r.date AS days,
                       r.implied_volatility / 100.0::float8 AS vol
                {source}
                {prices}
                WHERE m.product_id = ANY(%(ids)s::uuid[])
                  AND r.date = ANY(%(dates)s::date[])
                  AND m.maturity_date BETWEEN %(start)s::date + %(min_days)s AND %(end)s::date + %(max_days)s
                  AND m.maturity_date BETWEEN r.date + %(min_days)s AND r.date + %(max_days)s
                  AND r.implied_volatility / 100.0::float8 BETWEEN %(min_vol)s AND %(max_vol)s
                  AND {price} / i.strike::float8 BETWEEN %(min_ratio)s AND %(max_ratio)s
                ORDER BY m.product_id, r.date, i.strike, i.option_type, m.maturity_date
            ) samples
            GROUP BY product_id, date
        """).format(
            price=price,
            prices=prices,
            source=source,
        )
        if not dates:
            return []
        params = {
            "ids": self.normalize_filter(product_ids, UUID),
            "dates": sorted(set(dates)),
            "start": min(dates),
            "end": max(dates),
            "min_days": MIN_DAYS,
            "max_days": MAX_DAYS,
            "min_vol": MIN_VOL,
            "max_vol": MAX_VOL,
            "min_ratio": MIN_MONEYNESS,
            "max_ratio": MAX_MONEYNESS,
        }
        with self.connection.transaction(), self.connection.cursor(binary=True) as cursor:
            cursor.execute(query, params, prepare=False)
            return cast(list[VolSurfaceSample], cursor.fetchall())

    @log_method
    def get_vols_grid(
        self, product_ids: UUID | Sequence[UUID], ref_date: Date, schema: Schema = Schema.LSEG
    ) -> T:
        query = sql.SQL("""
            SELECT
                i.instrument_id,
                m.maturity_date,
                i.strike,
                i.option_type,
                r.implied_volatility
            FROM {} AS r
            JOIN {} AS i
                ON r.instrument_id = i.instrument_id
            JOIN {} AS m
                ON i.maturity_id = m.maturity_id
            JOIN {} AS p
                ON m.product_id = p.product_id
            WHERE p.product_id = ANY(%(ids)s::uuid[])
                AND r.date = %(ref_date)s
                AND m.maturity_date > %(ref_date)s
                AND r.implied_volatility IS NOT NULL
                AND r.implied_volatility > 0
                AND r.implied_volatility < 'Infinity'
            ORDER BY
                p.product_id,
                m.maturity_date,
                i.strike,
                i.option_type
        """).format(
            self.resolve_option_reference_table(schema).identifier,
            tables_registry.Instruments_Table.identifier,
            tables_registry.Maturities_Table.identifier,
            tables_registry.Products_Table.identifier,
        )

        params = {
            "ids": self.normalize_filter(product_ids, UUID),
            "ref_date": ref_date,
        }

        return self.read_query(query, params)

    @log_method
    def get_fitted_volsurface(
        self,
        product_ids: UUID | Sequence[UUID],
        start_date: Date,
        end_date: Date,
        model_id: str,
        schema: Schema = Schema.LSEG,
    ) -> T:
        query = sql.SQL("""
            SELECT
                date,
                product_id,
                parameter_name,
                parameter_value
            FROM {}
            WHERE date BETWEEN %(start_date)s AND %(end_date)s
                AND product_id = ANY(%(ids)s::UUID[])
                AND model_id = %(model_id)s
            ORDER BY date, product_id, parameter_name
        """).format(tables_registry.VOL_FIT_TABLES[schema].identifier)

        params = {
            "start_date": start_date,
            "end_date": end_date,
            "ids": self.normalize_filter(product_ids, UUID),
            "model_id": model_id,
        }

        frame = self.read_query(query, params)
        return self._adapter.pivot(
            frame,
            index=("date", "product_id"),
            columns="parameter_name",
            values="parameter_value",
        )

    @log_method
    def get_forward_prices(
        self,
        maturity_ids: UUID | Sequence[UUID],
        start_date: Date,
        end_date: Date,
        schema: Schema = Schema.DOLT,
    ) -> T:
        if schema == Schema.DOLT:
            table = tables_registry.Dolt_ForwardPrices_View
        else:
            raise NotImplementedError("Forward prices are only available for Dolt")

        query = sql.SQL(
            """
            SELECT
                f.date,
                p.name,
                m.maturity_date,
                f.price
            FROM {} f
            JOIN {} m
            ON f.maturity_id = m.maturity_id
            JOIN {} p
            ON m.product_id = p.product_id
            WHERE
                f.date BETWEEN %(start_date)s AND %(end_date)s
                AND f.maturity_id = ANY(%(ids)s::UUID[])
            ORDER BY f.date, m.maturity_date
            """
        ).format(
            table.identifier,
            tables_registry.Maturities_Table.identifier,
            tables_registry.Products_Table.identifier,
        )

        params = {
            "start_date": start_date,
            "end_date": end_date,
            "ids": self.normalize_filter(maturity_ids, UUID),
        }
        return self.read_query(query, params)
