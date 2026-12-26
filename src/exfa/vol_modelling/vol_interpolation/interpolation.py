from __future__ import annotations

from collections.abc import Sequence
from datetime import date as Date
from uuid import UUID

import numpy as np
lazy import polars as pl

from exfa.config import TradingCalendar
from exfa.provider import PostgresProvider
from exfa.utils import get_trading_days

DEFAULT_TENORS = (20, 60, 90, 120, 240)


def interpolate_variance(
    start_date: Date,
    start_variance: float,
    end_date: Date,
    end_variance: float,
    date: Date,
) -> np.float64 | None:
    """
    Interpolate annualized variance in calendar days or extrapolate to the left.

    Return None after the last maturity or when extrapolation gives a negative
    or nonfinite variance.
    """

    if start_date >= end_date:
        raise ValueError("Start maturity must precede end maturity")
    if date > end_date:
        return None

    if date == start_date:
        variance = start_variance
    elif date == end_date:
        variance = end_variance
    else:
        weight = (date - start_date).days / (end_date - start_date).days
        variance = start_variance + weight * (end_variance - start_variance)
    return np.float64(variance) if np.isfinite(variance) and variance >= 0 else None


def load_variances(
    provider: PostgresProvider[pl.DataFrame],
    product_ids: UUID | Sequence[UUID],
    start_date: Date,
    end_date: Date,
    tenors: Sequence[int] = DEFAULT_TENORS,
    calendar: TradingCalendar = TradingCalendar.NASDAQ,
) -> pl.DataFrame:
    """
    Load constant-tenor ATM variance and volatility for each trading session.

    Tenors are positive calendar-day offsets. The output has one row per
    date, product and tenor. Volatility is the square root of the annualized
    variance and is expressed as a decimal. Both values are null when there
    is insufficient data or left extrapolation gives an invalid variance.
    """

    if start_date > end_date:
        raise ValueError("Start date must be on or before end date")
    if any(tenor <= 0 for tenor in tenors):
        raise ValueError("Tenors must be strictly positive")

    ids = list(dict.fromkeys([product_ids] if isinstance(product_ids, UUID) else product_ids))
    unique_tenors = list(dict.fromkeys(tenors))
    rows = []
    if ids and unique_tenors:
        for date in get_trading_days(start_date, end_date, calendar):
            brackets = provider.get_bracketing_maturities(ids, date, unique_tenors)
            for row in brackets.iter_rows(named=True):
                target = row["target_date"]
                right_date = row["next_maturity_date"]
                variance = None
                if target == right_date:
                    variance = row["next_variance"]
                elif right_date is not None:
                    left_date = row["prev_maturity_date"]
                    following_date = row["following_maturity_date"]
                    if left_date is not None:
                        variance = interpolate_variance(
                            left_date,
                            row["prev_variance"],
                            right_date,
                            row["next_variance"],
                            target,
                        )
                    elif following_date is not None:
                        variance = interpolate_variance(
                            right_date,
                            row["next_variance"],
                            following_date,
                            row["following_variance"],
                            target,
                        )
                rows.append((date, row["product_id"], row["tenor"], target, variance))

    return pl.DataFrame(
        rows,
        schema={
            "date": pl.Date,
            "product_id": pl.String,
            "tenor": pl.Int32,
            "target_date": pl.Date,
            "variance": pl.Float64,
        },
        orient="row",
    ).with_columns(volatility=pl.col("variance").sqrt())
