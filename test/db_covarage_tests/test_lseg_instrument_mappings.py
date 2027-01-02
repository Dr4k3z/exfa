import os
from datetime import date as Date
from decimal import Decimal
from uuid import uuid4

import pytest

from data.lseg_jobs.set_up import get_instruments as job
from exfa import PolarsAdapter, PostgresConfig, PostgresProvider
from exfa.data_model import Instrument, Maturity, Product


@pytest.mark.skipif(
    not os.getenv("EXFA_TEST_DATABASE", ""),
    reason="Requires a test database with the catalog schema",
)
def test_retry_partial_mapping_until_complete() -> None:
    config = PostgresConfig(database=os.environ["EXFA_TEST_DATABASE"])
    product = Product(name=str(uuid4()))
    maturity = Maturity(product=product, maturity_date=Date(2025, 1, 17))
    with (
        PostgresProvider(config=config, adapter=PolarsAdapter()) as provider,
        provider.connection.transaction(force_rollback=True),
    ):
        connection = provider.connection
        connection.execute(
            "INSERT INTO catalog.products (product_id, name) VALUES (%s, %s)",
            (product.product_id, product.name),
        )
        connection.execute(
            "INSERT INTO catalog.maturities (maturity_id, product_id, maturity_date) VALUES (%s, %s, %s)",
            (maturity.maturity_id, product.product_id, maturity.maturity_date),
        )
        assert job.find_maturities_needing_lseg_instruments(
            provider, [product.product_id]
        ) == [maturity.maturity_id]
        connection.execute(
            """
            INSERT INTO catalog.instruments (maturity_id, instrument_name, strike, option_type, lseg_ric)
            VALUES (%s, 'call', 50, 'C', 'KEEP'), (%s, 'put', 50, 'P', '  ')
            """,
            (maturity.maturity_id, maturity.maturity_id),
        )
        assert job.find_maturities_needing_lseg_instruments(
            provider, [product.product_id]
        ) == [maturity.maturity_id]
        job.save_instruments(
            provider,
            [
                Instrument(
                    maturity=maturity,
                    strike=Decimal(50),
                    option_type="P",
                    exercise_type="A",
                    lseg_ric="FOUND",
                )
            ],
        )
        assert (
            job.find_maturities_needing_lseg_instruments(provider, [product.product_id]) == []
        )
        rows = provider.get_instruments(
            maturity_ids=maturity.maturity_id, columns=["lseg_ric"]
        )
        assert set(rows["lseg_ric"]) == {"KEEP", "FOUND"}
