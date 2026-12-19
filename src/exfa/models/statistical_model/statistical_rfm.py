from __future__ import annotations

from collections.abc import Callable
from typing import Self, override

import numpy as np

from exfa.models.rfm import RiskFactorModel, fitted_property
from exfa.rmt.utils import center_returns

from .ppca import estimate_ppca
from .residual_estimator import MPBulkEstimator, ResidualEstimator
from .systematic_estimator import SystematicEstimatorFactory


class StatisticalFactorModel(RiskFactorModel):
    def __init__(
        self,
        num_factors: int | None = None,
        systematic_estimator: SystematicEstimatorFactory | None = None,
        residual_estimator: Callable[[np.ndarray], ResidualEstimator] | None = None,
    ) -> None:
        if num_factors is not None:
            if num_factors < 1:
                raise ValueError("num_factors must be a positive integer")
            if systematic_estimator is not None or residual_estimator is not None:
                raise ValueError(
                    "num_factors selects PPCA and cannot be combined with estimators"
                )

        self._num_factors = num_factors
        self._systematic_estimator = systematic_estimator
        self._residual_estimator = (
            MPBulkEstimator if residual_estimator is None else residual_estimator
        )
        self._loadings: np.ndarray | None = None
        self._factor_returns: np.ndarray | None = None
        self._residual: float | np.ndarray | None = None

        super().__init__()

    @fitted_property
    @override
    def loadings(self) -> np.ndarray | None:
        return self._loadings

    @fitted_property
    @override
    def factor_returns(self) -> np.ndarray | None:
        return self._factor_returns

    @fitted_property
    def _residual_estimate(self) -> float | np.ndarray | None:
        return self._residual

    @fitted_property
    def residual_covariance(self) -> np.ndarray:
        residual = self._residual_estimate
        return (
            residual
            if isinstance(residual, np.ndarray)
            else residual * np.eye(self.num_assets)
        )

    @fitted_property
    @override
    def residual_variance(self) -> float | np.ndarray:
        residual = self._residual_estimate
        return residual.diagonal().copy() if isinstance(residual, np.ndarray) else residual

    @fitted_property
    @override
    def covariance(self) -> np.ndarray:
        return self.loadings @ self.loadings.T + self.residual_covariance

    @override
    def _fit(self, returns: np.ndarray, center: bool = True) -> Self:
        if self._num_factors is not None:
            if center:
                returns = returns - returns.mean(axis=1, keepdims=True)
            loadings, residual = estimate_ppca(returns, self._num_factors)
        else:
            if center:
                returns = center_returns(returns)
            estimator = self._residual_estimator(returns).fit(
                systematic_estimator=self._systematic_estimator, center=False
            )
            loadings = estimator.loadings
            matrix = estimator.residual_covariance
            diagonal = matrix.diagonal()
            if np.all(diagonal == diagonal[0]) and np.count_nonzero(
                matrix
            ) == np.count_nonzero(diagonal):
                residual = float(diagonal[0])
            else:
                residual = matrix

        factor_returns = np.linalg.lstsq(loadings, returns, rcond=None)[0]
        self._returns = returns
        self._factor_returns = factor_returns
        self._loadings = loadings
        self._residual = residual
        return self
