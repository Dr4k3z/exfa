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


Products_Table = PostgresTable(database=Database.EXFA, schema=Schema.CATALOG, base="products")
Maturities_Table = PostgresTable(database=Database.EXFA, schema=Schema.CATALOG, base="maturities")
Instruments_Table = PostgresTable(database=Database.EXFA, schema=Schema.CATALOG, base="instruments")

LSEG_ProductSymbols_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.CATALOG, base="product_symbols"
)
LSEG_OptionReferenceData_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="ref_data"
)
LSEG_RefDataMaturityStatus_View = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="ref_data_maturity_status"
)
LSEG_RefDataProductCoverage_View = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="ref_data_product_coverage"
)
LSEG_RefDataMaturityCoverage_View = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="ref_data_maturity_coverage"
)
LSEG_EquityPrices_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="equity_prices"
)
LSEG_EquityTRBC_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="equity_trbc"
)
LSEG_EquityFundamentals_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="equity_fundamentals"
)

LSEG_VolFit_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="vol_surface_fit"
)

OptionsDX_ReferenceData_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.OPTIONS_DX, base="ref_data"
)
OptionsDX_VolFit_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.OPTIONS_DX, base="vol_surface_fit"
)

Dolt_ForwardPrice_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.DOLT, base="forwardprice"
)
Dolt_Volatility_Table = PostgresTable(database=Database.EXFA, schema=Schema.DOLT, base="volatility")
Dolt_ReferenceData_View = PostgresTable(database=Database.EXFA, schema=Schema.DOLT, base="ref_data")
Dolt_ForwardPrices_View = PostgresTable(
    database=Database.EXFA, schema=Schema.DOLT, base="forward_prices"
)
Dolt_TransferStage_Table = PostgresTable(
    database=Database.EXFA, schema="pg_temp", base="dolt_transfer_stage"
)
Dolt_VolFit_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.DOLT, base="vol_surface_fit"
)

VOL_FIT_TABLES = {
    Schema.LSEG: LSEG_VolFit_Table,
    Schema.OPTIONS_DX: OptionsDX_VolFit_Table,
    Schema.DOLT: Dolt_VolFit_Table,
}

OptionCoverage_Table = PostgresTable(
    database=Database.EXFA, schema=Schema.LSEG, base="ref_data_coverage"
)
BulkUpsertStage_Table = PostgresTable(
    database=Database.EXFA, schema="pg_temp", base="bulk_upsert_stage"
)
