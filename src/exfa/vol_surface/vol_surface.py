from __future__ import annotations

from dataclasses import dataclass
from datetime import date as Date
from math import ceil
from typing import Self, override

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError
lazy import matplotlib.pyplot as plt
lazy import matplotlib.ticker as mticker
lazy import pandas as pd
lazy import polars as pl

from exfa.utils import TTM


@dataclass
class VolGrid:
    date: Date
    spot_price: np.float64

    maturity_dates: NDArray[np.datetime64]
    strikes: NDArray[np.float64]
    implied_vols: NDArray[np.float64]

    @property
    def moneyness(self) -> NDArray[np.float64]:
        return self.spot_price / self.strikes

    @property
    def times_to_maturity(self) -> NDArray[np.float64]:
        days = self.maturity_dates.astype("datetime64[D]") - np.datetime64(self.date, "D")
        return days.astype(np.float64) / 365.0

    @classmethod
    def from_pandas_df(cls, implied_vols: pd.DataFrame, date: Date, spot_price: np.float64) -> Self:
        return cls(
            date=date,
            spot_price=spot_price,
            maturity_dates=np.asarray(implied_vols.columns, dtype="datetime64[D]"),
            strikes=implied_vols.index.to_numpy(dtype=np.float64),
            implied_vols=implied_vols.to_numpy(dtype=np.float64, na_value=np.nan),
        )

    @classmethod
    def from_polars_df(
        cls,
        implied_vols: pl.DataFrame,
        date: Date,
        spot_price: np.float64,
        strike_column: str = "strike",
        maturity_column: str = "maturity_date",
        vol_column: str = "implied_volatility",
    ) -> Self:
        grid = (
            implied_vols.select(
                pl.col(strike_column).cast(pl.Float64),
                pl.col(maturity_column).cast(pl.Date),
                pl.col(vol_column).cast(pl.Float64),
            )
            .filter(
                (pl.col(maturity_column) > date)
                & pl.col(strike_column).is_finite()
                & (pl.col(strike_column) > 0)
                & pl.col(vol_column).is_finite()
                & (pl.col(vol_column) > 0)
            )
            .with_columns(pl.col(maturity_column).cast(pl.String), pl.col(vol_column) / 100.0)
            .pivot(
                on=maturity_column,
                index=strike_column,
                values=vol_column,
                aggregate_function="mean",
                sort_columns=True,
            )
            .sort(strike_column)
        )

        if grid.is_empty():
            raise ValueError("No valid implied volatility observations")

        maturities = [column for column in grid.columns if column != strike_column]

        return cls(
            date=date,
            spot_price=spot_price,
            maturity_dates=np.asarray(maturities, dtype="datetime64[D]"),
            strikes=grid[strike_column].to_numpy(),
            implied_vols=grid.select(maturities).to_numpy(),
        )


class VolSurface:
    def __init__(
        self, product_name: str, vol_grid: VolGrid | None = None, ttm_convention: TTM = TTM.ACT_365
    ) -> None:
        self._product_name = product_name
        self._vol_grid = vol_grid
        self._ttm_convention = ttm_convention

    @property
    def product_name(self) -> str:
        return self._product_name

    @property
    def vol_grid(self) -> VolGrid:
        if self._vol_grid is None:
            raise NotFittedError("The VolSurface hasn't been fitted yet")
        return self._vol_grid

    def _fit(self, vol_grid: VolGrid) -> None:
        # Method overridden by child classes
        pass

    def fit(self, vol_grid: VolGrid) -> Self:
        self._fit(vol_grid)
        self._vol_grid = vol_grid
        return self


class ParametricVolSurface(VolSurface):
    """
    IV_{i,t,l} = a_{i,t} + b_{i,t}*(S_{t} / K_{i,l}) + c_{j,t}*(DTM_{j,l}) + epsilon_{i,t,l}
    """

    def __init__(
        self, product_name: str, vol_grid: VolGrid | None = None, ttm_convention: TTM = TTM.ACT_365
    ) -> None:
        super().__init__(product_name, vol_grid, ttm_convention)

        self._coefficients: NDArray[np.float32] | None = None

    @property
    def coefficients(self) -> tuple[np.float32, ...]:
        if self._coefficients is None:
            raise NotFittedError("The VolSurface hasn't been fitted yet")
        a, b, c = self._coefficients
        return np.float32(a), np.float32(b), np.float32(c)

    @property
    def vol_level(self) -> np.float32:
        return self.coefficients[0]

    @property
    def skew(self) -> np.float32:
        return self.coefficients[1]

    @property
    def term_structure(self) -> np.float32:
        return self.coefficients[2]

    @override
    def _fit(self, vol_grid: VolGrid) -> None:
        moneyness, maturities = np.meshgrid(
            vol_grid.moneyness - 1.0,
            vol_grid.times_to_maturity - self._ttm_convention,
            indexing="ij",
        )

        y = vol_grid.implied_vols.ravel()
        X = np.column_stack((np.ones(y.size), moneyness.ravel(), maturities.ravel()))

        # Remove missing or invalid observations.
        valid = np.isfinite(y) & (y > 0)
        X = X[valid]
        y = y[valid]

        if y.size < 3:
            raise ValueError("Insufficient volatility observations")

        coefficients, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)

        if rank < 3:
            raise ValueError(
                "Cannot uniquely estimate surface parameters: rank-deficient design matrix"
            )

        self._coefficients = coefficients

    def predict(
        self, strikes: NDArray[np.float64], times_to_maturity: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        a, b, c = self.coefficients
        strikes = np.asarray(strikes, dtype=np.float64)
        maturities = np.asarray(times_to_maturity, dtype=np.float64)
        return np.asarray(
            a
            + b * (self.vol_grid.spot_price / strikes - 1.0)
            + c * (maturities - self._ttm_convention)
        )

    @property
    def fitted_vols(self) -> NDArray[np.float64]:
        return self.predict(
            strikes=self.vol_grid.strikes[:, None],
            times_to_maturity=self.vol_grid.times_to_maturity[None, :],
        )

    @property
    def residuals(self) -> NDArray[np.float64]:
        return self.vol_grid.implied_vols - self.fitted_vols

    @property
    def rmse(self) -> float:
        observed = self.vol_grid.implied_vols
        valid = np.isfinite(observed) & (observed > 0)

        return float(np.sqrt(np.mean(self.residuals[valid] ** 2)))


def plot_3d(surface: ParametricVolSurface) -> Figure:
    grid = surface.vol_grid

    strikes, maturities = np.meshgrid(grid.strikes, grid.times_to_maturity * 365.0, indexing="ij")

    observed = grid.implied_vols
    fitted = surface.fitted_vols

    valid = np.isfinite(observed) & (observed > 0)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        strikes[valid],
        maturities[valid],
        observed[valid],
        color="tab:blue",
        s=8,
        alpha=0.6,
        label="Observed IV",
    )

    ax.plot_surface(
        strikes,
        maturities,
        fitted,
        color="tab:orange",
        alpha=0.4,
        linewidth=0,
        label="Fitted surface",
    )

    ax.set_xlabel("Strike")
    ax.set_ylabel("Days to maturity")
    ax.set_zlabel("Implied volatility")
    ax.zaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title(
        f"{surface.product_name} — Volatility Surface\n{grid.date} | RMSE: {surface.rmse:.2%}"
    )
    ax.view_init(elev=25, azim=-135)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_per_maturity(
    surface: ParametricVolSurface, ncols: int = 3, use_moneyness: bool = False
) -> Figure:
    grid = surface.vol_grid
    observed = grid.implied_vols
    fitted = surface.fitted_vols

    n_maturities = grid.maturity_dates.size
    ncols = min(ncols, n_maturities)
    nrows = ceil(n_maturities / ncols)

    x = grid.moneyness if use_moneyness else grid.strikes
    xlabel = "Moneyness (S/K)" if use_moneyness else "Strike"
    atm = 1.0 if use_moneyness else grid.spot_price

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(5 * ncols, 3.5 * nrows),
        squeeze=False,
        sharey=True,
    )

    for j, ax in enumerate(axes.ravel()):
        if j >= n_maturities:
            ax.set_visible(False)
            continue

        y = observed[:, j]
        y_hat = fitted[:, j]
        valid = np.isfinite(y) & (y > 0)
        ax.scatter(
            x[valid],
            y[valid],
            color="tab:blue",
            s=12,
            alpha=0.7,
            label="Observed IV",
        )
        ax.plot(
            x[valid],
            y_hat[valid],
            color="tab:orange",
            linewidth=1.8,
            label="Fitted IV",
        )
        ax.axvline(
            atm,
            color="gray",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
            label="ATM",
        )

        rmse = float(np.sqrt(np.mean((y[valid] - y_hat[valid]) ** 2))) if valid.any() else np.nan
        dtm = round(float(grid.times_to_maturity[j]) * 365.0)
        ax.set_title(f"{grid.maturity_dates[j]} — {dtm} DTM\nRMSE: {rmse:.2%}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Implied volatility")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.grid(alpha=0.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.96),
    )
    fig.suptitle(f"{surface.product_name} — Volatility Smiles ({grid.date})", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig
