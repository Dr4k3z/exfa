from math import ceil

import numpy as np
from matplotlib.figure import Figure
lazy import matplotlib.pyplot as plt
lazy import matplotlib.ticker as mticker

from .vol_surface import VolSurface, VolSurfaceParameters


def plot_3d[ParametersT: VolSurfaceParameters](surface: VolSurface[ParametersT]) -> Figure:
    grid = surface.vol_grid

    strikes, maturities = np.meshgrid(grid.strikes, grid.times_to_maturity * 365.0, indexing="ij")

    observed = grid.implied_vols
    fitted = surface.get_fitted_vols()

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
        f"{surface.product_name} — Volatility Surface\n{grid.date} | RMSE: {surface.get_rmse():.2%}"
    )
    ax.view_init(elev=25, azim=-135)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_per_maturity[ParametersT: VolSurfaceParameters](
    surface: VolSurface[ParametersT], ncols: int = 3, use_moneyness: bool = False
) -> Figure:
    grid = surface.vol_grid
    observed = grid.implied_vols
    fitted = surface.get_fitted_vols()

    n_maturities = grid.maturity_dates.size
    ncols = min(ncols, n_maturities)
    nrows = ceil(n_maturities / ncols)

    prices = grid.compute_reference_prices(grid.times_to_maturity)
    ratio = "F/K" if grid.forward_prices is not None else "S/K"
    xlabel = f"Moneyness ({ratio})" if use_moneyness else "Strike"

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

        x = prices[j] / grid.strikes if use_moneyness else grid.strikes
        atm = 1.0 if use_moneyness else prices[j]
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
