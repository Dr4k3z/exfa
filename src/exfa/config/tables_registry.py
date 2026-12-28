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
OptionReferenceData_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="ref_data"
)

OptionsDXProducts_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.OPTIONS_DX, base="products"
)
OptionsDXMaturities_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.OPTIONS_DX, base="maturities"
)
OptionsDXInstruments_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.OPTIONS_DX, base="instruments"
)
OptionsDXReferenceData_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.OPTIONS_DX, base="ref_data"
)

EquityPrices_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="equity_prices"
)
EquityTRBC_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="equity_trbc"
)
EquityFundamentals_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="equity_fundamentals"
)

VolFit_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="vol_surface_fit"
)

DoltForwardPrice_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.DOLT_VOLATILITIES, base="forwardprice"
)
DoltVolatility_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.DOLT_VOLATILITIES, base="volatility"
)
DoltTransferStage_Table = PostgresTable(
    database=Database.EXFA, schema="pg_temp", base="dolt_transfer_stage"
)
