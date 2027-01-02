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
        X, y, _ = self.compute_sample(vol_grid)
        return self.fit_sample(X, y)

    @classmethod
    def fit_sample(
        cls, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> ParametersT:
        """
        Fit the fixed window within a shared sample of eligible option quotes.
        """

        # The batch query also supplies longer maturities for standard LST and LSCT.
        within_window = X[:, 1] <= cls.max_days / 365.0
        if not within_window.all():
            X, y = X[within_window], y[within_window]
        if y.size < len(cls.parameter_type._fields):
            raise FitFailedWarning("Insufficient volatility observations")

        ratios, maturities = X.T
        times = np.intersect1d(maturities[ratios <= 1], maturities[ratios >= 1])
        reference = cls.reference_days / 365.0
        if times.size < 2 or not times[0] <= reference <= times[-1]:
            raise FitFailedWarning("Need two ATM-supported expiries spanning 45 days")

        design = cls.compute_design(ratios, maturities)
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank < design.shape[1]:
            raise FitFailedWarning("Cannot uniquely estimate a rank-deficient surface")
        return cls.parameter_type(*coefficients)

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
