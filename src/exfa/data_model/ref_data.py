from datetime import date as Date
from typing import final, override
from uuid import UUID

import polars as pl

from .utils import DataModel, polars_dtype


@final
class RefData(DataModel):
    date: Date
    instrument_id: UUID

    # Market Prices
    open_price: float | None = None
    close_price: float | None = None
    high_price: float | None = None
    low_price: float | None = None
    bid: float | None = None
    ask: float | None = None
    mid_price: float | None = None
    bid_indicative: float | None = None
    ask_indicative: float | None = None
    theo: float | None = None

    # Volatilities
    implied_volatility: float | None = None
    implied_volatility_ask: float | None = None
    implied_volatility_bid: float | None = None

    # Greeks
    delta: float | None = None
    gamma: float | None = None
    vega: float | None = None
    theta: float | None = None
    rho: float | None = None

    # Trading Activity
    volume: float | None = None
    open_interest: int | None = None
    percentage_px_change: float | None = None
    net_absolute_px_change: float | None = None

    @classmethod
    @override
    def database_fields(cls) -> tuple[str, ...]:
        return tuple(cls.model_fields)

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
