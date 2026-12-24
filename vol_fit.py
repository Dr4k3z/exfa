from datetime import date as Date
from time import perf_counter

import numpy as np

from exfa.provider import PolarsAdapter, PostgresProvider
from exfa.utils import logger
from exfa.vol_surface import ParametricVolSurface, VolGrid

if __name__ == "__main__":
    ref_date = Date(2026, 12, 18)
    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        product_ids = provider.find_products("AAPL")
        vol_grid = provider.get_vols_grid(product_ids=product_ids, ref_date=ref_date)

        spot_price = np.float64(
            provider.get_reference_underlying_prices(
                product_ids, start_date=ref_date, end_date=ref_date
            )
            .get_column("close")
            .item()
        )

    vol_grid = VolGrid.from_polars_df(vol_grid, ref_date, spot_price)

    logger.info("Started VolSurface fitting")
    vol_surface = ParametricVolSurface("AAPL")
    start = perf_counter()
    vol_surface.fit(vol_grid)
    end = perf_counter()
    logger.info(f"Fitting completed. Time elapsed {end - start}")
