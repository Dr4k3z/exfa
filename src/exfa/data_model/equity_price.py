from collections.abc import Iterable
from datetime import date as Date
from typing import final, override
from uuid import UUID

from pydantic import ConfigDict, Field, FiniteFloat, NonNegativeInt
lazy import polars as pl

from .utils import DataModel, polars_dtype


@final
class EquityPrice(DataModel):
    model_config = ConfigDict(
        validate_by_name=True,
        validate_by_alias=True,
    )

    date: Date = Field(validation_alias="DATE")
    product_id: UUID

    close: FiniteFloat = Field(validation_alias="TRDPRC_1")
    high: FiniteFloat | None = Field(default=None, validation_alias="HIGH_1")
    low: FiniteFloat | None = Field(default=None, validation_alias="LOW_1")
    ask: FiniteFloat | None = Field(default=None, validation_alias="ASK")
    bid: FiniteFloat | None = Field(default=None, validation_alias="BID")
    vwap: FiniteFloat | None = Field(default=None, validation_alias="VWAP")
    volume: NonNegativeInt | None = Field(default=None, validation_alias="ACVOL_UNS")

    @classmethod
    @override
    def database_fields(cls) -> tuple[str, ...]:
        return tuple(cls.model_fields)

    @classmethod
    def lseg_fields(cls) -> tuple[str, ...]:
        return tuple(
            field.validation_alias
            for name, field in cls.model_fields.items()
            if name != "date" and isinstance(field.validation_alias, str)
        )

    @classmethod
    def polars_schema(cls) -> pl.Schema:
        return pl.Schema(
            {
                name: polars_dtype(cls.model_fields[name].annotation)
                for name in cls.database_fields()
            }
        )


def equity_price_to_dataframe(observations: Iterable[EquityPrice]) -> pl.DataFrame:
    records = [
        {
            **observation.to_db_row(),
            "product_id": str(observation.product_id),
        }
        for observation in observations
    ]

    return pl.from_dicts(
        records,
        schema=EquityPrice.polars_schema(),
    )
