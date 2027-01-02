import os
from datetime import date as Date
from unittest.mock import Mock
from uuid import uuid4

import pytest

from data.lseg_jobs.set_up import get_instruments, get_maturities
from exfa import PolarsAdapter, PostgresConfig, PostgresProvider
from exfa.data_model import Maturity, Product


@pytest.mark.skipif(
    not os.getenv("EXFA_TEST_DATABASE", ""),
    reason="Requires a test database with the catalog schema",
)
def test_fill_annual_target_and_keep_nonmonthly_expiry() -> None:
    config = PostgresConfig(database=os.environ["EXFA_TEST_DATABASE"])
    product = Product(
        name=str(uuid4()), underlying_ric=f"{uuid4()}.DE", underlying_currency="Euro"
    )
    first = Maturity(product=product, maturity_date=Date(2027, 1, 15))
    other_year = Maturity(product=product, maturity_date=Date(2028, 1, 21))
    with (
        PostgresProvider(config=config, adapter=PolarsAdapter()) as postgres,
        postgres.connection.transaction(force_rollback=True),
    ):
        postgres.connection.execute(
            """
            INSERT INTO catalog.products (product_id, name, underlying_ric, underlying_currency)
            VALUES (%s, %s, %s, %s)
            """,
            (
                product.product_id,
                product.name,
                product.underlying_ric,
                product.underlying_currency,
            ),
        )
        assert get_maturities.find_maturity_gaps(postgres, 2027, 2, product.name) == {
            product: set()
        }
        get_maturities.save_maturities(postgres, [first, other_year])
        gaps = get_maturities.find_maturity_gaps(postgres, 2027, 2, product.name)
        assert gaps == {product: {first.maturity_date}}

        provider = Mock()
        provider.select_liquid_expiries.return_value = [Date(2027, 1, 28)]
        selected = get_maturities.load_maturities(
            provider, product, 2027, Date(2027, 1, 1), gaps[product], max_maturities=2
        )
        get_maturities.save_maturities(postgres, selected)
        assert get_maturities.find_maturity_gaps(postgres, 2027, 2, product.name) == {}
        assert get_instruments.find_maturities_needing_lseg_instruments(
            postgres, [product.product_id], Date(2027, 1, 1), Date(2027, 12, 31)
        ) == [first.maturity_id, selected[0].maturity_id]

        unknown = Maturity(product=Product(name=str(uuid4())), maturity_date=Date(2027, 3, 5))
        valid = Maturity(product=product, maturity_date=Date(2027, 3, 12))
        result = get_maturities.save_maturities(postgres, [unknown, valid])
        assert result.inserted == 1
        assert [row.position for row in result.rejected_rows] == [0]
        assert valid.maturity_id in postgres.find_maturities(product.product_id)
