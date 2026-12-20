from __future__ import annotations
from matplotlib.pylab import isin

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
from pydantic import BaseModel
lazy import pandas as pd
lazy import polars as pl
lazy import pyarrow as pa

from exfa.config import PostgresTable, normalize_lseg_assets, tables_registry
from exfa.data_model.products import Product
from exfa.utils import log_method, logger

from .adapters import Adapter, PandasAdapter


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
        model: type[BaseModel],
        columns: Sequence[str] | None = None,
    ) -> sql.Composed:
        fields = model.model_fields
        selected = list(fields) if columns is None else list(columns)

        if not selected:
            raise ValueError("At least one column must be selected")

        if unknown := set(selected) - fields.keys():
            raise ValueError(f"Unknown columns: {sorted(unknown)}")

        if len(set(selected)) != len(selected):
            raise ValueError("Duplicate column names are not allowed")

        return sql.SQL(", ").join(map(sql.Identifier, selected))

    @staticmethod
    def normalize_filter[V](values: V | Sequence[V] | None) -> list[V] | None:
        if values is None:
            return None

        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            return list(values)

        return [cast(V, values)]

    @log_method
    def insert_dataframe_into_table(
        self,
        table: PostgresTable,
        df: pd.DataFrame | pl.DataFrame,
        drop_unknown_columns: bool = True,
        conflict_columns: str | Sequence[str] = (),
        preserve_null_columns: str | Sequence[str] = (),
        immutable_columns: str | Sequence[str] = (),
    ) -> InsertResult:
        """
        Write dataframe rows and report rejected rows by zero-based position.
        Immutable columns are inserted once and excluded from conflict updates.
        """

        inserted = 0
        rejected: list[InsertResult.RejectedRow] = []
        keys = (
            (conflict_columns,)
            if isinstance(conflict_columns, str)
            else tuple(conflict_columns)
        )
        preserve_nulls = (
            {preserve_null_columns}
            if isinstance(preserve_null_columns, str)
            else set(preserve_null_columns)
        )
        immutable = (
            {immutable_columns}
            if isinstance(immutable_columns, str)
            else set(immutable_columns)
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

            target: sql.Composable = sql.Identifier(table.schema, table.base)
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
                    query += sql.SQL(" DO UPDATE SET {}").format(
                        sql.SQL(", ").join(assignments)
                    )
                else:
                    query += sql.SQL(" DO NOTHING")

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

            query = query.format(
                *(sql.Identifier(table.schema, table.base) for table in tables)
            )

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

    @log_method
    def get_equity_classifications(self, assets: str | Sequence[str] | None = None) -> T:
        """
        Read current equity classifications for the selected assets.
        """

        params = {"assets": normalize_lseg_assets(assets) if assets is not None else None}
        query = """
            SELECT *
            FROM {}
            WHERE (%(assets)s::text[] IS NULL OR asset = ANY(%(assets)s))
            ORDER BY asset
        """
        return self.read_query(
            query, params, tables=(tables_registry.EquityClassification_Table,)
        )

    @log_method
    def get_value_fundamentals(
        self,
        assets: str | Sequence[str] | None = None,
        start_date: Date | None = None,
        end_date: Date | None = None,
    ) -> T:
        """
        Read historical fundamentals, including shares outstanding, for an inclusive date range.
        """

        params = {
            "assets": normalize_lseg_assets(assets) if assets is not None else None,
            "start_date": start_date,
            "end_date": end_date,
        }
        query = """
            SELECT *
            FROM {}
            WHERE (%(assets)s::text[] IS NULL OR asset = ANY(%(assets)s))
              AND (%(start_date)s::date IS NULL OR date >= %(start_date)s)
              AND (%(end_date)s::date IS NULL OR date <= %(end_date)s)
            ORDER BY date, asset
        """
        return self.read_query(
            query,
            params,
            tables=(tables_registry.ValueFundamentals_Table,),
            index=("date", "asset"),
        )

    @log_method
    def get_reference_prices(
        self,
        assets: str | Sequence[str] | None = None,
        *,
        start_date: Date | None = None,
        end_date: Date | None = None,
    ) -> T:
        """
        Read historical market prices for the selected assets and inclusive date range.
        """

        params = {
            "assets": normalize_lseg_assets(assets) if assets is not None else None,
            "start_date": start_date,
            "end_date": end_date,
        }
        query = """
            SELECT *
            FROM {}
            WHERE (%(assets)s::text[] IS NULL OR asset = ANY(%(assets)s))
              AND (%(start_date)s::date IS NULL OR date >= %(start_date)s)
              AND (%(end_date)s::date IS NULL OR date <= %(end_date)s)
            ORDER BY date, asset
        """
        return self.read_query(
            query, params, tables=(tables_registry.RefPrices_Table,), index=("date", "asset")
        )

    @log_method
    def find_products(self, product_names: str | Sequence[str] | None = None) -> list[UUID]:
        """
        Find product IDs by exact product name.
        """

        query = """
            SELECT product_id FROM {}
            WHERE (%(names)s::text[] IS NULL OR name = ANY(%(names)s))
            ORDER BY name
        """
        names = [product_names] if isinstance(product_names, str) else product_names
        params = {"names": [name.strip() for name in names] if names is not None else None}
        return self._find_catalog_ids(query, params, (tables_registry.Products_Table,))

    @log_method
    def get_products(
        self,
        product_ids: UUID | Sequence[UUID] | None = None,
        columns: Sequence[str] | None = None,
    ) -> T:
        """
        Read products from the catalog.
        """

        table = tables_registry.Products_Table
        query = sql.SQL(
            """
            SELECT {}
            FROM {}
            WHERE (%(ids)s::uuid[] IS NULL OR product_id = ANY(%(ids)s::uuid[]))
            ORDER BY name
            """
        ).format(
            self.build_projection(Product, columns), sql.Identifier(table.schema, table.base)
        )
        return self.read_query(query, {"ids": normalize_catalog_ids(product_ids)})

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
            raise ValueError(
                "Minimum maturity date must be on or before maximum maturity date"
            )
        query = """
            SELECT maturity_id FROM {}
            WHERE (%(ids)s::uuid[] IS NULL OR product_id = ANY(%(ids)s))
              AND (%(first)s::date IS NULL OR maturity_date >= %(first)s)
              AND (%(last)s::date IS NULL OR maturity_date <= %(last)s)
            ORDER BY product_id, maturity_date
        """
        params = {
            "ids": normalize_catalog_ids(product_ids),
            "first": min_maturity_date,
            "last": max_maturity_date,
        }
        return self._find_catalog_ids(query, params, (tables_registry.Maturities_Table,))

    @log_method
    def get_maturities(
        self,
        maturity_ids: UUID | Sequence[UUID] | None = None,
        *,
        without_instruments: bool = False,
    ) -> T:
        """
        Read maturities, optionally restricted to those without instruments.
        """

        query = """
            SELECT m.maturity_id::text AS maturity_id, m.product_id::text AS product_id, m.maturity_date
            FROM {} AS m
            WHERE (%(ids)s::uuid[] IS NULL OR m.maturity_id = ANY(%(ids)s))
        """
        tables = (tables_registry.Maturities_Table,)
        if without_instruments:
            query += """
                AND NOT EXISTS (
                    SELECT 1 FROM {} AS i WHERE i.maturity_id = m.maturity_id
                )
            """
            tables += (tables_registry.Instruments_Table,)
        query += " ORDER BY m.product_id, m.maturity_date"
        return self.read_query(
            query,
            {"ids": normalize_catalog_ids(maturity_ids)},
            tables,
        )

    @log_method
    def find_instruments(
        self, instrument_names: str | Sequence[str] | None = None
    ) -> list[UUID]:
        """
        Find instrument IDs by exact canonical contract name.
        """

        query = (
            """
            SELECT instrument_id FROM (
                SELECT i.instrument_id, """
            + INSTRUMENT_NAME_SQL
            + """ AS instrument_name
                FROM {} AS i JOIN {} AS m USING (maturity_id) JOIN {} AS p USING (product_id)
            ) AS named
            WHERE (%(names)s::text[] IS NULL OR instrument_name = ANY(%(names)s))
            ORDER BY instrument_name, instrument_id
        """
        )
        names = [instrument_names] if isinstance(instrument_names, str) else instrument_names
        params = {"names": [name.strip() for name in names] if names is not None else None}
        return self._find_catalog_ids(query, params, INSTRUMENT_CATALOG_TABLES)

    @log_method
    def get_instruments(
        self,
        instrument_ids: UUID | Sequence[UUID] | None = None,
        *,
        maturity_ids: UUID | Sequence[UUID] | None = None,
        min_maturity_date: Date | None = None,
    ) -> T:
        """
        Read instruments and canonical names, with UUIDs and exact strikes as text.
        """

        query = (
            """
            SELECT i.instrument_id::text AS instrument_id, i.maturity_id::text AS maturity_id,
                   i.name, i.exercise_type::text AS exercise_type, i.currency, m.maturity_date,
                   p.underlying_ric,
                   trim_scale(i.strike)::text AS strike, i.option_type::text AS option_type,
                   """
            + INSTRUMENT_NAME_SQL
            + """ AS instrument_name
            FROM {} AS i JOIN {} AS m USING (maturity_id) JOIN {} AS p USING (product_id)
            WHERE (%(ids)s::uuid[] IS NULL OR i.instrument_id = ANY(%(ids)s))
              AND (%(maturities)s::uuid[] IS NULL OR i.maturity_id = ANY(%(maturities)s))
              AND (%(first)s::date IS NULL OR m.maturity_date >= %(first)s)
            ORDER BY m.product_id, m.maturity_date, i.strike, i.option_type
        """
        )
        params = {
            "ids": normalize_catalog_ids(instrument_ids),
            "maturities": normalize_catalog_ids(maturity_ids),
            "first": min_maturity_date,
        }
        return self.read_query(query, params, INSTRUMENT_CATALOG_TABLES)

    def _find_catalog_ids(
        self, query: LiteralString, params: Params, tables: Sequence[PostgresTable]
    ) -> list[UUID]:
        statement = sql.SQL(query).format(
            *(sql.Identifier(table.schema, table.base) for table in tables)
        )
        with self.connection.transaction(), self.connection.cursor() as cursor:
            cursor.execute(statement, params)
            return [identifier for (identifier,) in cursor.fetchall()]


def normalize_catalog_ids(ids: UUID | Sequence[UUID] | None) -> list[UUID] | None:
    """
    Convert optional UUID filters to arrays psycopg can bind.
    """

    if ids is None:
        return None
    return [ids] if isinstance(ids, UUID) else list(ids)


INSTRUMENT_NAME_SQL = """
    p.name || ' - ' || to_char(m.maturity_date, 'YYYY-MM-DD') || ' - ' ||
    trim_scale(i.strike)::text || ' - ' || i.option_type
"""
INSTRUMENT_CATALOG_TABLES = (
    tables_registry.Instruments_Table,
    tables_registry.Maturities_Table,
    tables_registry.Products_Table,
)
