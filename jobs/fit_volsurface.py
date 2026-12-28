from argparse import ArgumentParser, Namespace
from collections.abc import Iterator
from datetime import date as Date
from typing import Literal
from uuid import UUID

import numpy as np
from sklearn.exceptions import FitFailedWarning
lazy import polars as pl

from exfa.config import TradingCalendar, tables_registry
from exfa.provider import PolarsAdapter, PostgresProvider
from exfa.utils import get_last_trading_day, get_trading_days, logger
lazy from exfa.vol_modelling.vol_surface import (
    LSCTVolSurface,
    LSTVolSurface,
    VolGrid,
    VolGridError,
)


def fetch_vol_grids(
    provider: PostgresProvider[pl.DataFrame],
    product_id: UUID,
    start_date: Date,
    end_date: Date,
) -> Iterator[VolGrid]:
    for ref_date in get_trading_days(start_date, end_date, TradingCalendar.NASDAQ):
        try:
            vol_grid = provider.get_vols_grid(product_id, ref_date)
            spot_price = np.float64(
                provider.get_reference_underlying_prices(
                    product_id,
                    start_date=ref_date,
                    end_date=ref_date,
                )
                .get_column("close")
                .item()
            )
            grid = VolGrid.from_polars_df(vol_grid, ref_date, spot_price)
        except VolGridError as exc:
            logger.warning(f"Skipping {product_id} on {ref_date}: {exc}")
            continue

        yield grid


def write_fit_data_into_postgres(
    provider: PostgresProvider[pl.DataFrame], fit_result: pl.DataFrame
) -> None:
    if fit_result.is_empty():
        return

    result = provider.insert_dataframe_into_table(
        tables_registry.VolFit_Table,
        fit_result,
        conflict_columns=("date", "product_id", "model_id", "parameter_name"),
        atomic=True,
    )
    logger.info(f"Wrote {result.inserted} volatility surface parameter rows")


class CLIArgs(Namespace):
    products: list[str]
    start_date: Date
    end_date: Date
    model: Literal["lst", "lstc"]


def parse_args() -> CLIArgs:
    parser = ArgumentParser()
    parser.add_argument(
        "--product", "--products", dest="products", nargs="+", type=str, default=["TSLA"]
    )
    parser.add_argument("--start-date", type=Date.fromisoformat, default=None)
    parser.add_argument("--end-date", type=Date.fromisoformat, default=None)
    parser.add_argument("--model", type=str, choices=["lst", "lsct"])
    return parser.parse_args(namespace=CLIArgs())


def resolve_volsurface_model(model: str) -> type[LSTVolSurface | LSCTVolSurface]:
    models = {
        "lst": LSTVolSurface,
        "lsct": LSCTVolSurface,
    }

    try:
        return models.get(model, LSTVolSurface)
    except KeyError:
        raise ValueError(f"Unknown VolSurface model: {model!r}") from None


if __name__ == "__main__":
    args = parse_args()

    product_names = args.products
    start_date = args.start_date or get_last_trading_day(TradingCalendar.NASDAQ, n_last=3)
    end_date = args.end_date or get_last_trading_day(TradingCalendar.NASDAQ, n_last=2)
    VolSurfaceModel = resolve_volsurface_model(args.model)

    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        product_ids = provider.find_products(product_names)
        products = provider.get_products(product_ids, columns=("product_id", "name"))

        for row in products.iter_rows(named=True):
            name = row["name"]
            product_id = UUID(row["product_id"])
            vol_surface = VolSurfaceModel(name)
            for vol_grid in fetch_vol_grids(provider, product_id, start_date, end_date):
                try:
                    vol_surface.fit(vol_grid)
                    vol_surface.insert_fit_result_into_postgres(provider)
                    logger.info(f"Fitted {vol_surface.model_id()} for {name} on {vol_grid.date}")
                except FitFailedWarning as err:
                    logger.warning(f"Fitting {name} on {vol_grid.date} failed due to: {err}")
