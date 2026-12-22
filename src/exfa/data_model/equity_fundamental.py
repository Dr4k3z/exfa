from collections.abc import Iterable
from datetime import date as Date
from typing import final, override
from uuid import UUID

from pydantic import ConfigDict, Field, FiniteFloat, PositiveInt
lazy import polars as pl

from .utils import DataModel, polars_dtype


@final
class EquityFundamental(DataModel):
    model_config = ConfigDict(
        validate_by_name=True,
        validate_by_alias=True,
    )

    date: Date
    product_id: UUID

    revenue: FiniteFloat | None = Field(default=None, validation_alias="TR.Revenue")
    market_cap: FiniteFloat | None = Field(
        default=None, validation_alias="TR.CompanyMarketCap"
    )
    shares_outstanding: PositiveInt | None = Field(
        default=None, validation_alias="TR.SharesOutstanding"
    )
    book_value: FiniteFloat | None = Field(default=None, validation_alias="TR.TotalEquity")
    operating_cash_flow: FiniteFloat | None = Field(
        default=None, validation_alias="TR.CashFromOperatingAct"
    )

    @classmethod
    @override
    def database_fields(cls) -> tuple[str, ...]:
        return tuple(cls.model_fields)

    @classmethod
    def lseg_fields(cls) -> tuple[str, ...]:
        return tuple(
            field.validation_alias
            for field in cls.model_fields.values()
            if isinstance(field.validation_alias, str)
        )

    @classmethod
    def polars_schema(cls) -> pl.Schema:
        return pl.Schema(
            {
                name: polars_dtype(cls.model_fields[name].annotation)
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
