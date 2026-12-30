from __future__ import annotations

from argparse import ArgumentParser, Namespace
from collections.abc import Iterator, Sequence
from datetime import date as Date
from itertools import batched
from typing import Literal, get_args
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import FitFailedWarning
lazy import polars as pl

from exfa.config import TradingCalendar
from exfa.config.enums import Schema
from exfa.config.tables_registry import VOL_FIT_TABLES
from exfa.provider import PolarsAdapter, PostgresProvider
from exfa.utils import get_last_trading_day, get_trading_days, logger
from exfa.vol_surface.synthetic_forward import (
    compute_synthetic_forward_price,
    get_synthetic_forward_position,
)
from exfa.vol_surface.vol_surface import compute_regression_sample
lazy from exfa.vol_surface import (
    FixedLSCTVolSurface,
    FixedLSTVolSurface,
    LSCTVolSurface,
    LSTVolSurface,
    VolGrid,
    VolGridError,
)

SYNTHETIC_FORWARD_PRODUCTS = (".SPX", "0#.STOXX50E")


def fetch_forward_prices(
    provider: PostgresProvider[pl.DataFrame],
    product_id: UUID,
    start_date: Date,
    end_date: Date,
    db_schema: Schema,
) -> pl.DataFrame:
    if db_schema == Schema.DOLT:
        maturity_ids = provider.find_maturities(
            product_id,
            min_maturity_date=start_date,
        )

        return provider.get_forward_prices(maturity_ids, start_date, end_date, db_schema).select(
            "date", "maturity_date", "price"
        )

    if db_schema in (Schema.LSEG, Schema.OPTIONS_DX):
        product_name = (
            provider.get_products(product_id, columns=("name",)).get_column("name").item()
        )

        if product_name not in SYNTHETIC_FORWARD_PRODUCTS:
            raise ValueError(f"Synthetic forward estimation is not enabled for {product_name!r}")

        observations = get_synthetic_forward_position(
            provider,
            start_date,
            end_date,
            product_name,
            db_schema,
        )

        if observations.is_empty():
            return pl.DataFrame(
                schema={
                    "date": pl.Date,
                    "maturity_date": pl.Date,
                    "price": pl.Float64,
                }
            )

        return compute_synthetic_forward_price(observations).select(
            "date",
            "maturity_date",
            pl.col("forward_price").alias("price"),
        )

    raise ValueError(f"Unsupported forward price source: {db_schema}")


def fetch_vol_grids(
    provider: PostgresProvider[pl.DataFrame],
    product_id: UUID,
    start_date: Date,
    end_date: Date,
    db_schema: Schema = Schema.LSEG,
    price_basis: Literal["spot", "forward"] = "spot",
) -> Iterator[VolGrid]:
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date")

    curves: dict[Date, dict[Date, float]] = {}

    if price_basis == "forward":
        forwards = fetch_forward_prices(
            provider,
            product_id,
            start_date,
            end_date,
            db_schema,
        )

        for day, expiry, price in forwards.iter_rows():
            if price is None:
                continue

            price = float(price)

            if not np.isfinite(price) or price <= 0:
                continue

            curve = curves.setdefault(day, {})

            if expiry in curve and curve[expiry] != price:
                raise VolGridError(
                    f"Conflicting forwards for {product_id} on {day}, expiry {expiry}"
                )

            curve[expiry] = price

    elif price_basis != "spot":
        raise ValueError(f"Unknown price basis {price_basis!r}")

    for ref_date in get_trading_days(start_date, end_date, TradingCalendar.NASDAQ):
        try:
            observations = provider.get_vols_grid(product_id, ref_date, db_schema)

            if observations.is_empty():
                raise VolGridError("No implied volatility data")

            if price_basis == "forward":
                curve = curves.get(ref_date, {})

                if not curve:
                    raise VolGridError("No valid forward prices")

                observations = observations.filter(pl.col("maturity_date").is_in(list(curve)))

                if observations.is_empty():
                    raise VolGridError("No implied volatility data with matching forwards")

                grid = VolGrid.from_polars_df(
                    observations,
                    ref_date,
                    forward_prices=curve,
                )

            else:
                prices = provider.get_reference_underlying_prices(
                    product_id,
                    start_date=ref_date,
                    end_date=ref_date,
                    columns=["close"],
                )

                if prices.height != 1:
                    raise VolGridError(f"Expected one underlying close, found {prices.height}")

                grid = VolGrid.from_polars_df(
                    observations,
                    ref_date,
                    np.float64(prices.item()),
                )

        except VolGridError as exc:
            logger.warning(f"Skipping {product_id} on {ref_date}: {exc}")
            continue

        yield grid


ModelName = Literal["lst", "lsct", "fixed-lst", "fixed-lsct"]


type SurfaceModel = type[LSTVolSurface | LSCTVolSurface | FixedLSTVolSurface | FixedLSCTVolSurface]


class CLIArgs(Namespace):
    products: list[str]
    start_date: Date | None
    end_date: Date | None
    models: list[ModelName]
    data_source: Schema
    price_basis: Literal["spot", "forward"]

    @property
    def model(self) -> ModelName:
        """
        Preserve single-model access for callers requesting exactly one model.
        """

        (model,) = self.models
        return model


def parse_args() -> CLIArgs:
    parser = ArgumentParser()
    parser.add_argument("--product", "--products", dest="products", nargs="+", default=["TSLA"])
    parser.add_argument("--start-date", type=Date.fromisoformat)
    parser.add_argument("--end-date", type=Date.fromisoformat)
    parser.add_argument(
        "--model", dest="models", choices=get_args(ModelName), nargs="+", default=["lst"]
    )
    parser.add_argument(
        "--data-source", type=str.lower, choices=list(VOL_FIT_TABLES), default="lseg"
    )
    parser.add_argument(
        "--price-basis",
        choices=["spot", "forward"],
        default="spot",
        help="Use the LSEG close, Dolt forwards or supported synthetic index forwards",
    )
    args = parser.parse_args(namespace=CLIArgs())
    args.data_source = Schema(args.data_source)
    if args.price_basis == "forward" and args.data_source != Schema.DOLT:
        for product in args.products:
            if product not in SYNTHETIC_FORWARD_PRODUCTS:
                parser.error(f"Synthetic forward estimation is not enabled for {product!r}")
    return args


def resolve_volsurface_model(model: str) -> SurfaceModel:
    models = {
        "lst": LSTVolSurface,
        "lsct": LSCTVolSurface,
        "fixed-lst": FixedLSTVolSurface,
        "fixed-lsct": FixedLSCTVolSurface,
    }
    try:
        return models[model]
    except KeyError:
        raise ValueError(f"Unknown VolSurface model: {model!r}") from None


type FitRow = tuple[Date, str, str, str, float]


def iter_regression_samples(
    provider: PostgresProvider[pl.DataFrame],
    products: dict[UUID, str],
    days: Sequence[Date],
    schema: Schema,
    use_forwards: bool,
) -> Iterator[tuple[UUID, Date, NDArray[np.float64], NDArray[np.float64]]]:
    if not days:
        return
    if use_forwards and schema != Schema.DOLT:
        # Synthetic forwards depend on put-call quotes and are computed in Python.
        requested = set(days)
        for product_id in products:
            for grid in fetch_vol_grids(
                provider, product_id, min(days), max(days), schema, "forward"
            ):
                if grid.date in requested:
                    X, y, _ = compute_regression_sample(grid)
                    yield product_id, grid.date, X, y
        return

    samples = provider.request_vol_surface_samples(
        list(products), days, schema, use_forwards=use_forwards
    )
    for product_id, day, ratios, durations, vols in samples:
        X = np.column_stack((ratios, np.asarray(durations, dtype=np.float64) / 365.0))
        y = np.asarray(vols, dtype=np.float64)
        yield product_id, day, X, y


def compute_fit_rows(
    provider: PostgresProvider[pl.DataFrame],
    products: dict[UUID, str],
    days: Sequence[Date],
    schema: Schema,
    price_basis: Literal["spot", "forward"],
    models: Sequence[SurfaceModel],
) -> Iterator[FitRow]:
    if price_basis not in ("spot", "forward"):
        raise ValueError(f"Unknown price basis {price_basis!r}")
    use_forwards = price_basis == "forward"
    model_ids = {model: model.resolve_model_id(use_forwards=use_forwards) for model in models}
    for product_id, day, X, y in iter_regression_samples(
        provider, products, days, schema, use_forwards
    ):
        for model, model_id in model_ids.items():
            try:
                parameters = model.fit_sample(X, y)
            except FitFailedWarning as err:
                logger.debug(f"Skipping {model_id} for {products[product_id]} on {day}: {err}")
                continue
            for key, value in parameters._asdict().items():
                yield day, str(product_id), model_id, key, float(value)


def fit_vol_surfaces(
    provider: PostgresProvider[pl.DataFrame],
    products: dict[UUID, str],
    days: Sequence[Date],
    schema: Schema,
    price_basis: Literal["spot", "forward"],
    models: Sequence[SurfaceModel],
) -> None:
    """
    Limit memory and transaction size to 320 product-days per batch.
    """

    for sessions in batched(days, 20, strict=False):
        for group in batched(products.items(), 16, strict=False):
            rows = list(
                compute_fit_rows(provider, dict(group), sessions, schema, price_basis, models)
            )
            if rows:
                provider.insert_dataframe_into_table(
                    VOL_FIT_TABLES[schema],
                    pl.DataFrame(
                        rows,
                        schema=[
                            "date",
                            "product_id",
                            "model_id",
                            "parameter_name",
                            "parameter_value",
                        ],
                        orient="row",
                    ),
                    conflict_columns=("date", "product_id", "model_id", "parameter_name"),
                    atomic=True,
                )
            fitted = len({row[:3] for row in rows})
            requested = len(group) * len(sessions) * len(set(models))
            logger.info(
                f"{sessions[0]} to {sessions[-1]} ({group[0][1]} to {group[-1][1]}): "
                f"fitted {fitted}/{requested} surfaces"
            )


if __name__ == "__main__":
    args = parse_args()
    start_date = args.start_date or get_last_trading_day(TradingCalendar.NASDAQ, n_last=3)
    end_date = args.end_date or get_last_trading_day(TradingCalendar.NASDAQ, n_last=2)
    models = [resolve_volsurface_model(name) for name in dict.fromkeys(args.models)]
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date")
    days = get_trading_days(start_date, end_date, TradingCalendar.NASDAQ)
    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        product_ids = provider.find_products(args.products)
        products = provider.get_products(product_ids, columns=("product_id", "name"))
        fit_vol_surfaces(
            provider,
            {UUID(pid): name for pid, name in products.iter_rows()},
            days,
            args.data_source,
            args.price_basis,
            models,
        )
