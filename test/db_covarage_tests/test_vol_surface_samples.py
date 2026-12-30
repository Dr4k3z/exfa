from datetime import date as Date
from typing import Literal

import numpy as np
import pytest

from exfa.config.enums import Schema
from exfa.provider import PolarsAdapter, PostgresProvider
from exfa.vol_surface.vol_surface import compute_regression_sample
from jobs.fit_volsurface import compute_fit_rows, fetch_vol_grids, resolve_volsurface_model


@pytest.mark.parametrize(
    ("schema", "basis", "day"),
    [
        (Schema.DOLT, "forward", Date(2022, 1, 5)),
        (Schema.DOLT, "spot", Date(2025, 1, 8)),
        (Schema.LSEG, "spot", Date(2026, 12, 4)),
    ],
)
def test_compare_postgres_samples_with_daily_grid(
    schema: Schema, basis: Literal["spot", "forward"], day: Date
) -> None:
    with PostgresProvider(adapter=PolarsAdapter()) as provider, provider.connection.transaction():
        provider.connection.execute("SET TRANSACTION READ ONLY")
        ids = provider.find_products("AAPL")
        if not ids:
            pytest.skip("AAPL is absent from the local catalog")
        grid = next(fetch_vol_grids(provider, ids[0], day, day, schema, basis), None)
        if grid is None:
            pytest.skip(f"No AAPL grid for {schema} on {day}")
        X, y, _ = compute_regression_sample(grid)
        samples = provider.request_vol_surface_samples(
            ids, [day, day], schema, use_forwards=basis == "forward"
        )
        if y.size == 0:
            assert not samples
            return
        [(product_id, session, ratios, days, vols)] = samples
        assert (product_id, session) == (ids[0], day)
        np.testing.assert_allclose(ratios, X[:, 0], rtol=1e-14)
        np.testing.assert_allclose(np.asarray(days) / 365.0, X[:, 1], rtol=1e-14)
        np.testing.assert_allclose(vols, y, rtol=1e-14)


@pytest.mark.parametrize(
    ("product", "schema", "basis", "day"),
    [
        ("AAPL", Schema.DOLT, "spot", Date(2026, 11, 11)),
        ("AAPL", Schema.DOLT, "forward", Date(2026, 11, 11)),
        ("AAPL", Schema.LSEG, "spot", Date(2026, 11, 11)),
        (".SPX", Schema.LSEG, "forward", Date(2026, 12, 16)),
    ],
)
def test_compare_batch_fits_with_daily_grid(
    product: str, schema: Schema, basis: Literal["spot", "forward"], day: Date
) -> None:
    models = [
        resolve_volsurface_model(name) for name in ("lst", "lsct", "fixed-lst", "fixed-lsct")
    ]
    with PostgresProvider(adapter=PolarsAdapter()) as provider, provider.connection.transaction():
        provider.connection.execute("SET TRANSACTION READ ONLY")
        ids = provider.find_products(product)
        if not ids:
            pytest.skip(f"{product} is absent from the local catalog")
        grid = next(fetch_vol_grids(provider, ids[0], day, day, schema, basis), None)
        if grid is None:
            pytest.skip(f"No {product} grid for {schema} on {day}")
        rows = list(compute_fit_rows(provider, {ids[0]: product}, [day], schema, basis, models))

    expected = {}
    for model in models:
        surface = model(product).fit(grid)
        for key, value in surface.parameters._asdict().items():
            expected[day, str(ids[0]), surface.fitted_model_id, key] = float(value)
    assert len(rows) == len(expected)
    assert {row[:4]: row[4] for row in rows} == pytest.approx(expected, rel=1e-12, abs=1e-12)
