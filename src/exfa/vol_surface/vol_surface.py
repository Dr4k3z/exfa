from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date as Date
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError
lazy import pandas as pd
lazy import polars as pl

from exfa import PostgresProvider
from exfa.config import PostgresTable, tables_registry
from exfa.config.vol_surface import (
    MAX_DAYS,
    MAX_MONEYNESS,
    MAX_VOL,
    MIN_DAYS,
    MIN_MONEYNESS,
    MIN_VOL,
)
from exfa.utils import TTM


class VolGridError(ValueError): ...


@dataclass
class VolGrid:
    date: Date
    spot_price: np.float64 | None

    maturity_dates: NDArray[np.datetime64]
    strikes: NDArray[np.float64]
    implied_vols: NDArray[np.float64]
    option_types: NDArray[np.str_]
    forward_prices: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        if self.forward_prices is None:
            if self.spot_price is None or not np.isfinite(self.spot_price) or self.spot_price <= 0:
                raise VolGridError("Spot price must be finite and positive")
        elif self.spot_price is not None:
            raise VolGridError("Supply either spot or forward prices")
        elif (
            self.forward_prices.shape != self.maturity_dates.shape
            or not np.all(np.isfinite(self.forward_prices) & (self.forward_prices > 0))
            or np.any(self.times_to_maturity[1:] <= self.times_to_maturity[:-1])
        ):
            raise VolGridError("Expected one positive finite forward per increasing maturity")

    def compute_reference_prices(self, maturities: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Interpolate forwards linearly between observed expiries without extrapolating.
        """

        if self.forward_prices is None:
            return np.full_like(maturities, self.spot_price, dtype=np.float64)
        return np.asarray(
            np.interp(
                maturities,
                self.times_to_maturity,
                self.forward_prices,
                left=np.nan,
                right=np.nan,
            )
        )

    @property
    def moneyness(self) -> NDArray[np.float64]:
        if self.forward_prices is not None:
            return self.forward_prices / self.strikes[:, None]
        assert self.spot_price is not None
        return np.full(self.maturity_dates.shape, self.spot_price) / self.strikes[:, None]

    @property
    def times_to_maturity(self) -> NDArray[np.float64]:
        days = self.maturity_dates.astype("datetime64[D]") - np.datetime64(self.date, "D")
        return days.astype(np.float64) / 365.0

    @classmethod
    def from_pandas_df(
        cls,
        implied_vols: pd.DataFrame,
        date: Date,
        spot_price: np.float64,
        option_type_level: str = "option_type",
        strike_level: str | int = "strike",
    ) -> VolGrid:
        index = implied_vols.index
        if isinstance(index, pd.MultiIndex):
            strikes = index.get_level_values(strike_level)
            option_types = np.asarray(index.get_level_values(option_type_level), dtype=np.str_)
        else:
            strikes = index
            option_types = np.full(len(index), "", dtype=np.str_)

        return cls(
            date=date,
            spot_price=spot_price,
            maturity_dates=np.asarray(implied_vols.columns, dtype="datetime64[D]"),
            strikes=strikes.to_numpy(dtype=np.float64),
            implied_vols=implied_vols.to_numpy(dtype=np.float64, na_value=np.nan),
            option_types=option_types,
        )

    @classmethod
    def from_polars_df(
        cls,
        implied_vols: pl.DataFrame,
        date: Date,
        spot_price: np.float64 | None = None,
        strike_column: str = "strike",
        maturity_column: str = "maturity_date",
        vol_column: str = "implied_volatility",
        option_type_column: str = "option_type",
        *,
        forward_prices: Mapping[Date, float] | None = None,
    ) -> VolGrid:
        if forward_prices is not None:
            implied_vols = implied_vols.filter(
                pl.col(maturity_column).cast(pl.Date).is_in(list(forward_prices))
            )
            if implied_vols.is_empty():
                raise VolGridError("No matching forward prices for observed expiries")
        grid = (
            implied_vols.select(
                pl.col(strike_column).cast(pl.Float64),
                pl.col(maturity_column).cast(pl.Date),
                pl.col(vol_column).cast(pl.Float64),
                pl.col(option_type_column).cast(pl.String),
            )
            .filter(
                (pl.col(maturity_column) > date)
                & pl.col(strike_column).is_finite()
                & (pl.col(strike_column) > 0)
                & pl.col(vol_column).is_finite()
                & (pl.col(vol_column) > 0)
                & pl.col(option_type_column).is_in(["C", "P"])
            )
            .with_columns(
                pl.col(maturity_column).cast(pl.String),
                pl.col(vol_column) / 100.0,
            )
            .pivot(
                on=maturity_column,
                index=[strike_column, option_type_column],
                values=vol_column,
                aggregate_function="mean",
                sort_columns=True,
            )
            .sort([strike_column, option_type_column])
        )

        if grid.is_empty():
            raise VolGridError("No valid implied volatility observations")

        maturities = [
            column for column in grid.columns if column not in (strike_column, option_type_column)
        ]

        return cls(
            date=date,
            spot_price=spot_price,
            maturity_dates=np.asarray(maturities, dtype="datetime64[D]"),
            strikes=grid[strike_column].to_numpy(),
            implied_vols=grid.select(maturities).to_numpy(),
            option_types=np.asarray(grid[option_type_column].to_list(), dtype=np.str_),
            forward_prices=(
                np.asarray(
                    [forward_prices[Date.fromisoformat(m)] for m in maturities],
                    dtype=np.float64,
                )
                if forward_prices is not None
                else None
            ),
        )


def compute_valid_mask(vol_grid: VolGrid) -> NDArray[np.bool_]:
    moneyness = vol_grid.moneyness
    maturities = vol_grid.times_to_maturity[None, :]
    vols = vol_grid.implied_vols

    return (
        np.isfinite(vols)
        & np.isfinite(moneyness)
        & np.isfinite(maturities)
        & (vols >= MIN_VOL)
        & (vols <= MAX_VOL)
        & (moneyness > 0)
        & (maturities > 0)
    )


def compute_regression_sample(
    vol_grid: VolGrid,
    *,
    max_days: int = MAX_DAYS,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    moneyness = vol_grid.moneyness
    maturities = np.broadcast_to(vol_grid.times_to_maturity, moneyness.shape)

    valid = (
        (vol_grid.implied_vols >= MIN_VOL)
        & (vol_grid.implied_vols <= MAX_VOL)
        & (moneyness >= MIN_MONEYNESS)
        & (moneyness <= MAX_MONEYNESS)
        & (maturities >= MIN_DAYS / 365.0)
        & (maturities <= max_days / 365.0)
    )

    X = np.column_stack((moneyness[valid], maturities[valid]))
    y = vol_grid.implied_vols[valid]

    return X, y, valid


class VolSurfaceParameters(Protocol):
    def _asdict(self) -> dict[str, float]: ...


class VolSurface[ParametersT: VolSurfaceParameters](ABC):
    max_days = MAX_DAYS

    def __init__(
        self,
        product_name: str,
        vol_grid: VolGrid | None = None,
        ttm_convention: TTM = TTM.ACT_365,
    ) -> None:
        self._product_name = product_name
        self._vol_grid = vol_grid
        self._ttm_convention = ttm_convention
        self._parameters: ParametersT | None = None

    @classmethod
    def model_id(cls) -> str:
        fullname = cls.__name__.lower()

        if "volsurface" in fullname:
            idx = fullname.index("volsurface")
            return fullname[:idx] + "_" + fullname[idx:]
        else:
            return fullname

    @classmethod
    def resolve_model_id(cls, *, use_forwards: bool) -> str:
        return cls.model_id() + ("_forward" if use_forwards else "")

    @property
    def fitted_model_id(self) -> str:
        return self.resolve_model_id(use_forwards=self.vol_grid.forward_prices is not None)

    @property
    def product_name(self) -> str:
        return self._product_name

    @property
    def vol_grid(self) -> VolGrid:
        if self._vol_grid is None:
            raise NotFittedError("The VolSurface hasn't been fitted yet")
        return self._vol_grid

    @property
    def parameters(self) -> ParametersT:
        if self._parameters is None:
            raise NotFittedError("The VolSurface hasn't been fitted yet")
        return self._parameters

    @abstractmethod
    def _fit(self, vol_grid: VolGrid) -> ParametersT: ...

    @abstractmethod
    def predict(
        self, strikes: NDArray[np.float64], times_to_maturity: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...

    def fit(self, vol_grid: VolGrid) -> Self:
        self._parameters = self._fit(vol_grid)
        self._vol_grid = vol_grid
        return self

    def get_fitted_vols(self) -> NDArray[np.float64]:
        return self.predict(
            strikes=self.vol_grid.strikes[:, None],
            times_to_maturity=self.vol_grid.times_to_maturity[None, :],
        )

    def get_residuals(self) -> NDArray[np.float64]:
        return self.vol_grid.implied_vols - self.get_fitted_vols()

    def get_rmse(self) -> float:
        observed = self.vol_grid.implied_vols
        valid = np.isfinite(observed) & (observed > 0)
        return float(np.sqrt(np.mean(self.get_residuals()[valid] ** 2)))

    @classmethod
    def compute_sample(
        cls, vol_grid: VolGrid
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        return compute_regression_sample(vol_grid, max_days=cls.max_days)

    def get_in_sample_rmse(self) -> float:
        _, _, mask = self.compute_sample(self.vol_grid)
        return float(np.sqrt(np.mean(self.get_residuals()[mask] ** 2)))

    def get_out_of_sample_rmse(self) -> float:
        _, _, in_sample = self.compute_sample(self.vol_grid)
        valid = compute_valid_mask(self.vol_grid)
        mask = valid & ~in_sample
        if not np.any(mask):
            return float("nan")
        return float(np.sqrt(np.mean(self.get_residuals()[mask] ** 2)))

    def insert_fit_result_into_postgres(
        self,
        provider: PostgresProvider[pl.DataFrame],
        table: PostgresTable = tables_registry.LSEG_VolFit_Table,
    ) -> None:

        product_id = provider.find_products(self.product_name)[0]
        df = pl.DataFrame(
            data=(
                (self.vol_grid.date, str(product_id), self.fitted_model_id, name, value)
                for name, value in self.parameters._asdict().items()
            ),
            schema={
                "date": pl.Date,
                "product_id": pl.String,
                "model_id": pl.String,
                "parameter_name": pl.String,
                "parameter_value": pl.Float64,
            },
            orient="row",
        )
        provider.insert_dataframe_into_table(
            table,
            df,
            conflict_columns=("date", "product_id", "model_id", "parameter_name"),
            atomic=True,
        )
