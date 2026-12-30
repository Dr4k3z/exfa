from __future__ import annotations

from typing import override

import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import FitFailedWarning

from .lst_surface import LSTParameters
from .lstc_surface import LSCTParameters
from .vol_surface import VolGrid, VolSurface


class FixedReferenceVolSurface[ParametersT: (LSTParameters, LSCTParameters)](
    VolSurface[ParametersT]
):
    """
    Fit 30–65 day quotes in fixed units of 0.05 moneyness and ten days.
    Require observed strikes around ATM at expiries spanning the 45-day reference.
    """

    max_days = 65
    reference_days = 45
    parameter_type: type[ParametersT]

    @classmethod
    def compute_design(
        cls, moneyness: NDArray[np.float64], maturities: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        x = (moneyness - 1.0) / 0.05
        t = (maturities - cls.reference_days / 365.0) / (10.0 / 365.0)
        columns = [np.ones_like(x), x]
        if cls.parameter_type is LSCTParameters:
            columns.append(x**2)
        columns.append(t)
        return np.stack(np.broadcast_arrays(*columns), axis=-1)

    @override
    def _fit(self, vol_grid: VolGrid) -> ParametersT:
        X, y, mask = self.compute_sample(vol_grid)
        if y.size < len(self.parameter_type._fields):
            raise FitFailedWarning("Insufficient volatility observations")

        ratios = vol_grid.moneyness
        at_money = (mask & (ratios <= 1)).any(axis=0) & (mask & (ratios >= 1)).any(axis=0)
        times = vol_grid.times_to_maturity[at_money]
        reference = self.reference_days / 365.0
        if times.size < 2 or not times.min() <= reference <= times.max():
            raise FitFailedWarning("Need two ATM-supported expiries spanning 45 days")

        design = self.compute_design(X[:, 0], X[:, 1])
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank < design.shape[1]:
            raise FitFailedWarning("Cannot uniquely estimate a rank-deficient surface")
        return self.parameter_type(*coefficients)

    @override
    def predict(
        self, strikes: NDArray[np.float64], times_to_maturity: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        parameters = self.parameters
        maturities = np.asarray(times_to_maturity, dtype=np.float64)
        ratios = self.vol_grid.compute_reference_prices(maturities) / np.asarray(
            strikes, dtype=np.float64
        )
        return np.asarray(self.compute_design(ratios, maturities) @ np.asarray(parameters))


class FixedLSTVolSurface(FixedReferenceVolSurface[LSTParameters]):
    """
    IV = level + skew * x + term_structure * t, centered at 45 days and ATM.
    """

    parameter_type = LSTParameters


class FixedLSCTVolSurface(FixedReferenceVolSurface[LSCTParameters]):
    """
    Add curvature * x² to fixed LST, preserving the ATM intercept and local slope.
    """

    parameter_type = LSCTParameters
