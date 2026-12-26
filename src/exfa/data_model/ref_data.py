from collections.abc import Iterable
from datetime import date as Date
from typing import final, override
from uuid import UUID

import polars as pl
from pydantic import ConfigDict, Field, FiniteFloat

from .utils import DataModel, polars_dtype


@final
class RefData(DataModel):
    model_config = ConfigDict(
        validate_by_name=True,
        validate_by_alias=True,
    )

    date: Date = Field(validation_alias="DATE")
    instrument_id: UUID

    # Market Prices
    open_price: float | None = Field(default=None, validation_alias="OPEN_PRC")
    close_price: float | None = Field(default=None, validation_alias="TRDPRC_1")
    high_price: float | None = Field(default=None, validation_alias="HIGH_1")
    low_price: float | None = Field(default=None, validation_alias="LOW_1")
    bid: float | None = Field(default=None, validation_alias="BID")
    ask: float | None = Field(default=None, validation_alias="ASK")
    mid_price: float | None = Field(default=None, validation_alias="MID_PRICE")
    bid_indicative: float | None = Field(default=None, validation_alias="BID_INDCTV")
    ask_indicative: float | None = Field(default=None, validation_alias="ASK_INDCTV")
    theo: float | None = Field(default=None, validation_alias="THEO_VALUE")

    # Volatilities
    implied_volatility: FiniteFloat | None = Field(validation_alias="IMP_VOLT")
    implied_volatility_ask: float | None = Field(default=None, validation_alias="IMP_VOLTA")
    implied_volatility_bid: float | None = Field(default=None, validation_alias="IMP_VOLTB")

    # Greeks
    delta: float | None = Field(default=None, validation_alias="DELTA")
    gamma: float | None = Field(default=None, validation_alias="GAMMA")
    vega: float | None = Field(default=None, validation_alias="VEGA")
    theta: float | None = Field(default=None, validation_alias="THETA")
    rho: float | None = Field(default=None, validation_alias="RHO")

    # Trading Activity
    volume: float | None = Field(default=None, validation_alias="ACVOL_UNS")
    open_interest: int | None = Field(default=None, validation_alias="OPINT_1")
    percentage_px_change: float | None = Field(default=None, validation_alias="PCTCHNG")
    net_absolute_px_change: float | None = Field(default=None, validation_alias="NETCHNG_1")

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
                name: polars_dtype(
                    UUID if name == "instrument_id" else cls.model_fields[name].annotation
                )
                for name in cls.database_fields()
            }
        )


def ref_data_to_dataframe(observations: Iterable[RefData]) -> pl.DataFrame:
    records = [
        {
            **observation.to_db_row(),
            "instrument_id": str(observation.instrument_id),
        }
        for observation in observations
    ]

    return pl.from_dicts(
        records,
        schema=RefData.polars_schema(),
    )
