from collections.abc import Iterable
from datetime import date as Date
from typing import final, override
from uuid import UUID

from pydantic import FiniteFloat, PositiveInt
lazy import polars as pl

from .utils import DataModel, polars_dtype


@final
class EquityFundamental(DataModel):
    date: Date
    product_id: UUID

    revenue: FiniteFloat | None = None
    market_cap: FiniteFloat | None = None
    shares_outstanding: PositiveInt | None = None
    book_value: FiniteFloat | None = None
    operating_cash_flow: FiniteFloat | None = None

    @classmethod
    @override
    def database_fields(cls) -> tuple[str, ...]:
        return tuple(cls.model_fields)

    @classmethod
    def polars_schema(cls) -> pl.Schema:
        return pl.Schema(
            {
                name: polars_dtype(
                    UUID if name == "product_id" else cls.model_fields[name].annotation
                )
                for name in cls.database_fields()
            }
        )


def equity_fundamental_to_dataframe(observations: Iterable[EquityFundamental]) -> pl.DataFrame:
    records = [
        {
            **observation.to_db_row(),
            "product_id": str(observation.product_id),
        }
        for observation in observations
    ]

    return pl.from_dicts(
        records,
        schema=EquityFundamental.polars_schema(),
    )
