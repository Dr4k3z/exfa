from typing import NamedTuple, override

import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import FitFailedWarning

from exfa.utils import TTM

from .vol_surface import VolGrid, VolSurface


class LSCTParameters(NamedTuple):
    vol_level: np.float64
    skew: np.float64
    curvature: np.float64
    term_structure: np.float64


class LSCTVolSurface(VolSurface[LSCTParameters]):
    """
    Level, Skew, Term Structure and Curvature VolSurface.

    IV = a + b * M_std + d * (M_std**2 - 1) + c * T_std + epsilon
    """

    def __init__(
        self,
        product_name: str,
        vol_grid: VolGrid | None = None,
        ttm_convention: TTM = TTM.ACT_365,
    ) -> None:
        super().__init__(product_name, vol_grid, ttm_convention)

        self._x_mean = np.zeros(2, dtype=np.float64)
        self._x_scale = np.ones(2, dtype=np.float64)

    @override
    def _fit(self, vol_grid: VolGrid) -> LSCTParameters:
        X, y, _ = self.compute_sample(vol_grid)
        parameters, self._x_mean, self._x_scale = self.solve_regression(X, y)
        return parameters

    @classmethod
    def fit_sample(
        cls, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> LSCTParameters:
        return cls.solve_regression(X, y)[0]

    @staticmethod
    def solve_regression(
        X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[LSCTParameters, NDArray[np.float64], NDArray[np.float64]]:
        if y.size < 4:
            raise FitFailedWarning("Insufficient volatility observations")

        x_mean = X.mean(axis=0)
        x_scale = X.std(axis=0, mean=x_mean[None, :])

        if np.any(x_scale == 0):
            raise FitFailedWarning("Regressors have zero variance")

        X_standardized = (X - x_mean) / x_scale
        moneyness = X_standardized[:, 0]
        maturities = X_standardized[:, 1]
        design = np.column_stack(
            (
                np.ones(y.size),
                moneyness,
                moneyness**2 - 1.0,
                maturities,
            )
        )

        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank < design.shape[1]:
            raise FitFailedWarning(
                "Cannot uniquely estimate surface parameters: rank-deficient design matrix"
            )

        parameters = LSCTParameters(
            vol_level=np.float64(coefficients[0]),
            skew=np.float64(coefficients[1]),
            curvature=np.float64(coefficients[2]),
            term_structure=np.float64(coefficients[3]),
        )

        return parameters, x_mean, x_scale

    @override
    def predict(
        self,
        strikes: NDArray[np.float64],
        times_to_maturity: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        a, b, d, c = self.parameters
        strikes = np.asarray(strikes, dtype=np.float64)
        maturities = np.asarray(times_to_maturity, dtype=np.float64)
        moneyness = self.vol_grid.compute_reference_prices(maturities) / strikes
        moneyness = (moneyness - self._x_mean[0]) / self._x_scale[0]
        maturities = (maturities - self._x_mean[1]) / self._x_scale[1]
        return np.asarray(a + b * moneyness + d * (moneyness**2 - 1.0) + c * maturities)
