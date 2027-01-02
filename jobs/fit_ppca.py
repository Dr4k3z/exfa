"""
Replicate Section 1.2 and Table 2 of Christoffersen, Fournier and Jacobs (2018).
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from datetime import date as Date
from pathlib import Path
from uuid import UUID

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from exfa.config.enums import Schema, TradingCalendar
from exfa.provider import PolarsAdapter, PostgresProvider
from exfa.utils import get_trading_days
from exfa.vol_surface import LSTVolSurface

FEATURES = ("vol_level", "skew", "term_structure")
INDEX = ".SPX"


def fetch_fits(
    provider: PostgresProvider[pl.DataFrame], start: Date, end: Date
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read stored LST coefficients. The index uses LSEG synthetic forwards.
    """

    if start > end:
        raise ValueError("Start date must be on or before end date")
    products = provider.get_products(columns=["product_id", "name", "asset_type"])
    stocks = products.filter(pl.col("asset_type") == "Ordinary Share", pl.col("name") != INDEX)
    index = products.filter(pl.col("name") == INDEX)
    if index.height != 1 or stocks.is_empty():
        raise ValueError("Expected .SPX and ordinary shares in the catalog")

    frames = []
    for universe, schema, suffix in [
        (stocks, Schema.DOLT, ""),
        (index, Schema.LSEG, "_forward"),
    ]:
        model = LSTVolSurface.model_id() + suffix
        fits = provider.get_fitted_volsurface(
            [UUID(pid) for pid in universe["product_id"]], start, end, model, schema=schema
        )
        if fits.is_empty() or not set(FEATURES).issubset(fits.columns):
            raise ValueError(f"No complete {model} fits in {schema} for {start} through {end}")
        complete = fits.filter(pl.all_horizontal(pl.col(*FEATURES).is_finite()))
        frames.append(
            complete.join(universe, on="product_id")
            .select("date", "name", *FEATURES)
            .to_pandas(date_as_object=True)
        )
    equities, benchmark = frames
    return equities, benchmark.drop(columns="name").set_index("date").sort_index()


def select_common_sample(
    observed: NDArray[np.bool_],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """
    Maximize complete stock-days with at least four dates and three stocks.

    Each missing cell forbids selecting both endpoints. For each axis, auxiliary
    variables earn decreasing rewards log(k) - log(k-1) after the first
    selection. Their sum is 1 + log(number selected), so the joint objective
    maximizes the product of the two counts without a nonlinear constraint.
    """

    dates, stocks = observed.shape
    if dates < 4 or stocks < 3:
        raise ValueError("Need at least four common dates and three stocks")
    if observed.all():
        return np.ones(dates, dtype=bool), np.ones(stocks, dtype=bool)

    # A feasible rectangle bounds the minimum coverage of every selected
    # row and column. Prune only cells that cannot match that lower bound.
    lower_bound = 12
    for matrix, min_width, min_height in ((observed, 3, 4), (observed.T, 4, 3)):
        order = np.argsort(-matrix.sum(axis=0))
        common = np.logical_and.accumulate(matrix[:, order], axis=1).sum(axis=0)
        widths = np.arange(1, len(order) + 1)
        valid = (widths >= min_width) & (common >= min_height)
        lower_bound = max(lower_bound, int((widths * common)[valid].max(initial=0)))
    keep_dates = np.ones(dates, dtype=bool)
    keep_stocks = np.ones(stocks, dtype=bool)
    while True:
        keep_stocks &= observed[keep_dates].sum(axis=0) * stocks >= lower_bound
        keep_dates &= observed[:, keep_stocks].sum(axis=1) * keep_dates.sum() >= lower_bound
        if dates == keep_dates.sum() and stocks == keep_stocks.sum():
            break
        dates, stocks = int(keep_dates.sum()), int(keep_stocks.sum())
        if dates < 4 or stocks < 3:
            raise ValueError("No complete sample with four dates and three stocks")
    observed = observed[np.ix_(keep_dates, keep_stocks)]

    size = dates + stocks
    missing_dates, missing_stocks = np.nonzero(~observed)
    pairs = np.column_stack((missing_dates, dates + missing_stocks))
    conflicts = coo_matrix(
        (np.ones(pairs.size), (np.repeat(np.arange(len(pairs)), 2), pairs.ravel())),
        shape=(len(pairs), 2 * size),
    )
    counts = np.zeros((4, 2 * size))
    counts[0, :dates] = counts[1, dates:size] = 1
    counts[2:] = counts[:2]
    counts[2, size : size + dates] = counts[3, size + dates :] = -1
    rewards = np.concatenate(
        [
            np.zeros(size),
            np.diff(np.log(np.arange(1, dates + 1)), prepend=-1),
            np.diff(np.log(np.arange(1, stocks + 1)), prepend=-1),
        ]
    )
    solution = milp(
        -rewards,
        integrality=np.repeat([1, 0], size),
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(conflicts, -np.inf, 1),
            LinearConstraint(counts, [4, 3, 0, 0], [np.inf, np.inf, 0, 0]),
        ],
        options={"mip_rel_gap": 0.0},
    )
    if not solution.success:
        raise ValueError(f"Cannot select a common sample: {solution.message}")
    keep_dates[keep_dates] = solution.x[:dates] > 0.5
    keep_stocks[keep_stocks] = solution.x[dates:size] > 0.5
    return keep_dates, keep_stocks


@dataclass
class PCAResults:
    panel: pd.DataFrame
    benchmark: pd.DataFrame
    summary: pd.DataFrame
    scores: pd.DataFrame
    loadings: pd.DataFrame
    filled: pd.DataFrame


def fit_pca(equities: pd.DataFrame, benchmark: pd.DataFrame, max_ffill: int = 3) -> PCAResults:
    """
    Fit separate covariance PCAs to the same balanced panel, holding out .SPX.
    """

    if max_ffill not in range(4):
        raise ValueError("max_ffill must be between zero and three trading sessions")
    # Keep each regression intact. Partial fits must never mix coefficients
    # from different dates. Count missing sessions before intersecting dates.
    fits = pd.concat(
        [equities, benchmark.rename_axis("date").reset_index().assign(name=INDEX)]
    )
    fits = fits.replace([np.inf, -np.inf], np.nan).dropna(subset=list(FEATURES))
    if INDEX not in fits["name"].values or not fits["name"].ne(INDEX).any():
        raise ValueError("Need complete fits for both ordinary shares and .SPX")
    sessions = get_trading_days(fits["date"].min(), fits["date"].max(), TradingCalendar.NASDAQ)
    wide = fits.pivot(index="date", columns="name", values=list(FEATURES)).reindex(sessions)
    original = wide[FEATURES[0]].notna()
    if max_ffill:
        wide = wide.ffill(limit=max_ffill)
    available = wide[FEATURES[0]].notna()
    candidates = available.loc[available[INDEX] & original.any(axis=1)].drop(columns=INDEX)
    dates, stocks = select_common_sample(candidates.to_numpy(dtype=bool))
    selected = candidates.index[dates]
    names = candidates.columns[stocks]
    panel = wide.loc[selected, pd.IndexSlice[:, names]]
    index = wide.xs(INDEX, axis=1, level="name").loc[selected]
    filled = ~original.loc[selected, [*names, INDEX]]

    scores, loadings, summaries = {}, {}, {}
    for feature in FEATURES:
        values = panel[feature].to_numpy(dtype=float)
        centered = values - values.mean(axis=0)
        left, singular, right = np.linalg.svd(centered, full_matrices=False)
        tolerance = np.finfo(float).eps * max(values.shape) * singular[0]
        count = min(3, int(np.count_nonzero(singular > tolerance)))
        if not count or not np.ptp(values, axis=0).any():
            raise ValueError(f"No time variation in {feature}")
        components = [f"PC{i + 1}" for i in range(count)]
        weights = right[:count].T
        signs = np.sign(weights[np.abs(weights).argmax(axis=0), np.arange(count)])
        loadings[feature] = pd.DataFrame(
            weights * signs, index=panel[feature].columns, columns=components
        )
        scores[feature] = pd.DataFrame(
            left[:, :count] * singular[:count] * signs, index=panel.index, columns=components
        )
        summary = loadings[feature].agg(["mean", "min", "max"]).T.add_suffix("_loading")
        summary["variance_share"] = singular[:count] ** 2 / (singular @ singular)
        summary["index_correlation"] = (
            scores[feature].corrwith(index[feature])
            if index[feature].nunique() > 1
            else np.nan
        )
        summaries[feature] = summary
    return PCAResults(
        panel,
        index,
        pd.concat(summaries, names=["feature", "component"]),
        pd.concat(scores, axis=1),
        pd.concat(loadings, axis=1),
        filled,
    )


def plot_components(results: PCAResults) -> Figure:
    """
    Compare index coefficients with stock PC1 scores as in Figure 1.
    """

    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True, layout="constrained")
    for row, feature in enumerate(FEATURES):
        for col, series in enumerate(
            (results.benchmark[feature], results.scores[feature]["PC1"])
        ):
            ax = axes[row, col]
            ax.plot(series.index, 100 * series, color=("#22577a", "#b55433")[col], lw=1.2)
            ax.grid(axis="y", alpha=0.25)
            ax.set_title(
                ("S&P 500" if col == 0 else "Stock PC1") + " · " + feature.replace("_", " "),
                loc="left",
            )
            ax.tick_params(axis="x", labelrotation=25)
        axes[row, 0].set_ylabel("IV points")
    return fig


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=Date.fromisoformat, default=Date.min)
    parser.add_argument("--end-date", type=Date.fromisoformat, default=Date.max)
    parser.add_argument(
        "--max-ffill",
        type=int,
        choices=range(4),
        default=3,
        help="Maximum consecutive trading sessions to carry a fit forward (default 3)",
    )
    parser.add_argument("--output", type=Path, default=Path("volatilities/ppca"))
    args = parser.parse_args()
    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        equities, benchmark = fetch_fits(provider, args.start_date, args.end_date)
    results = fit_pca(equities, benchmark, args.max_ffill)
    print(
        f"{len(results.loadings)} stocks × {len(results.panel)} dates, {results.panel.index[0]} to {results.panel.index[-1]}"
    )
    print(
        f"Forward-filled {results.filled.drop(columns=INDEX).to_numpy().sum()} stock-days and {results.filled[INDEX].sum()} index dates"
    )
    print(results.summary.round(4).to_string())
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("panel", "benchmark", "summary", "scores", "loadings", "filled"):
        getattr(results, name).to_csv(args.output / f"{name}.csv")
    figure = plot_components(results)
    figure.savefig(args.output / "figure1.pdf")
    plt.close(figure)


if __name__ == "__main__":
    main()
