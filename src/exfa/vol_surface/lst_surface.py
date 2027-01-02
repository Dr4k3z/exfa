from typing import NamedTuple, override

import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import FitFailedWarning

from exfa.utils import TTM

from .vol_surface import VolGrid, VolSurface


class LSTParameters(NamedTuple):
    vol_level: np.float64
    skew: np.float64
    term_structure: np.float64


class LSTVolSurface(VolSurface[LSTParameters]):
    """
    Level, Skew, Term Structure VolSurface
    IV = a + b * M_std + c * T_std + epsilon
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
    def _fit(self, vol_grid: VolGrid) -> LSTParameters:
        X, y, _ = self.compute_sample(vol_grid)
        parameters, self._x_mean, self._x_scale = self.solve_regression(X, y)
        return parameters

    @classmethod
    def fit_sample(
        cls, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> LSTParameters:
        return cls.solve_regression(X, y)[0]

    @staticmethod
    def solve_regression(
        X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[LSTParameters, NDArray[np.float64], NDArray[np.float64]]:
        if y.size < 3:
            raise FitFailedWarning("Insufficient volatility observations")

        # Standardize the regressors.
        x_mean = X.mean(axis=0)
        x_scale = X.std(axis=0, mean=x_mean[None, :])

        if np.any(x_scale == 0):
            raise FitFailedWarning("Regressors have zero variance")

        X_standardized = (X - x_mean) / x_scale
        design = np.column_stack((np.ones(y.size), X_standardized))
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)

        if rank < 3:
            raise FitFailedWarning(
                "Cannot uniquely estimate surface parameters: rank-deficient design matrix"
            )

        parameters = LSTParameters(
            vol_level=coefficients[0], skew=coefficients[1], term_structure=coefficients[2]
        )

        return parameters, x_mean, x_scale

    @override
    def predict(
        self, strikes: NDArray[np.float64], times_to_maturity: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        vol_level, skew, term_structure = self.parameters
        strikes = np.asarray(strikes, dtype=np.float64)
        maturities = np.asarray(times_to_maturity, dtype=np.float64)
        moneyness = self.vol_grid.compute_reference_prices(maturities) / strikes
        moneyness = (moneyness - self._x_mean[0]) / self._x_scale[0]
        maturities = (maturities - self._x_mean[1]) / self._x_scale[1]
        return np.asarray(vol_level + skew * moneyness + term_structure * maturities)
