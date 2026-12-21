from dataclasses import dataclass

from psycopg import sql

from .enums import Database, Schema


@dataclass(frozen=True, slots=True)
class PostgresTable:
    database: Database
    schema: str
    base: str

    @property
    def qualified_name(self) -> str:
        return f"{self.schema}.{self.base}"

    @property
    def identifier(self) -> sql.Identifier:
        return sql.Identifier(self.schema, self.base)


Products_Table = PostgresTable(database=Database.EXFA, schema=Schema.LSEG, base="products")
Maturities_Table = PostgresTable(database=Database.EXFA, schema=Schema.LSEG, base="maturities")
Instruments_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="instruments"
)
OptionReferencePrices_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="ref_prices"
)
OptionReferenceData_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="ref_data"
)
RefPrices_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="ref_underlying_prices"
)
EquityClassification_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="equity_classification"
)
ValueFundamentals_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="value_fundamentals"
)
