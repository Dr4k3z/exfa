from pytest import CaptureFixture

from exfa.config import tables_registry
from exfa.config.enums import Schema
from exfa.provider import PolarsAdapter, PostgresProvider


def test_report_unmapped_dolt_symbols(capsys: CaptureFixture[str]) -> None:
    with PostgresProvider(adapter=PolarsAdapter()) as provider, provider.connection.transaction():
        provider.connection.execute("SET TRANSACTION READ ONLY")
        symbols = provider.read_query(
            """
            WITH dolt_symbols AS (
                SELECT DISTINCT act_symbol FROM {}
                UNION
                SELECT DISTINCT act_symbol FROM {}
            )
            SELECT s.act_symbol, m.product_id IS NULL AS unmapped
            FROM dolt_symbols AS s
            LEFT JOIN {} AS m ON m.source = %s AND m.symbol = s.act_symbol
            ORDER BY s.act_symbol
            """,
            (Schema.DOLT,),
            tables=(
                tables_registry.Dolt_Volatility_Table,
                tables_registry.Dolt_ForwardPrice_Table,
                tables_registry.LSEG_ProductSymbols_Table,
            ),
        )

    unmapped = symbols.filter("unmapped")["act_symbol"]
    with capsys.disabled():
        print(f"Dolt symbols: {symbols.height:,} total, {len(unmapped):,} unmapped")
        for symbol in unmapped:
            print(f"  {symbol}")
