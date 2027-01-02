import os
from datetime import date as Date
from uuid import uuid4

import pytest

from exfa import PostgresConfig, PostgresProvider


@pytest.mark.skipif(
    not os.getenv("EXFA_TEST_DATABASE", ""),
    reason="Requires a test database with the catalog and LSEG option schemas",
)
def test_lseg_ref_data_coverage() -> None:
    config = PostgresConfig(database=os.environ["EXFA_TEST_DATABASE"])
    product, empty = str(uuid4()), str(uuid4())
    with (
        PostgresProvider(config=config) as provider,
        provider.connection.transaction(force_rollback=True),
    ):
        connection = provider.connection
        connection.execute(
            "INSERT INTO catalog.products (name) VALUES (%s), (%s)", (product, empty)
        )
        connection.execute(
            """
            INSERT INTO catalog.maturities (product_id, maturity_date)
            SELECT product_id, expiry
            FROM catalog.products CROSS JOIN (
                VALUES (DATE '2026-01-16'), (DATE '2026-02-20'),
                       (DATE '2026-03-20'), (DATE '2026-04-17')
            ) AS expiries(expiry)
            WHERE name = %s
            """,
            (product,),
        )
        connection.execute(
            """
            INSERT INTO catalog.instruments
                (maturity_id, instrument_name, strike, option_type, lseg_ric)
            SELECT maturity_id, name, strike, 'C',
                   CASE WHEN maturity_date = DATE '2026-02-20' AND strike = 100 THEN 'TEST.U'
                        WHEN strike = 110 THEN '   ' END
            FROM catalog.products JOIN catalog.maturities USING (product_id)
            CROSS JOIN (VALUES (100), (110)) AS strikes(strike)
            WHERE name = %s AND maturity_date < DATE '2026-04-01'
            """,
            (product,),
        )
        connection.execute(
            """
            INSERT INTO lseg.ref_data (instrument_id, date)
            SELECT instrument_id, day
            FROM catalog.products JOIN catalog.maturities USING (product_id)
            JOIN catalog.instruments USING (maturity_id)
            CROSS JOIN (VALUES (DATE '2026-01-02'), (DATE '2026-01-05'),
                               (DATE '2026-01-06'), (DATE '2026-01-08')) AS dates(day)
            WHERE name = %s AND maturity_date = DATE '2026-01-16'
              AND (strike = 100 OR day = DATE '2026-01-02')
            """,
            (product,),
        )

        summary = provider.get_lseg_ref_data_coverage([product, empty], summary=True)
        counts = summary.set_index("product_name")[
            [
                "catalog_maturities",
                "stored_maturities",
                "missing_maturities",
                "maturities_without_instruments",
                "maturities_without_rics",
                "maturities_without_ref_data",
            ]
        ]
        assert counts.loc[product].tolist() == [4, 1, 3, 1, 1, 1]
        assert counts.loc[empty].tolist() == [0, 0, 0, 0, 0, 0]

        details = provider.get_lseg_ref_data_coverage(product)
        assert details["without_instruments"].tolist() == [False, False, False, True]
        assert details["without_rics"].tolist() == [False, False, True, False]
        assert details["without_ref_data"].tolist() == [False, True, False, False]
        assert details["date_count"].tolist() == [4, 0, 0, 0]
        assert details["longest_consecutive_days"].tolist() == [2, 0, 0, 0]
        assert details["longest_consecutive_weekdays"].tolist() == [3, 0, 0, 0]
        assert details.iloc[0]["min_date"] == Date(2026, 1, 2)
        assert details.iloc[0]["max_date"] == Date(2026, 1, 8)
        assert details.iloc[1:][["min_date", "max_date"]].isna().all().all()
        assert provider.get_lseg_ref_data_coverage([]).empty
