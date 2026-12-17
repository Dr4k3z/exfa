from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import partial
from functools import partial
from typing import Self, override

import numpy as np
from numpy.typing import ArrayLike

from exfa.models.rfm import fitted_property
from exfa.rmt.marchenko_pastur import mp_positive_quantiles
from exfa.rmt.utils import center_returns, sample_eigenvalues

from .systematic_estimator import SystematicEstimator, SystematicEstimatorFactory


class ResidualEstimator(ABC):
    """
    Fit an RMT factor model to returns with assets in rows and observations in columns.

    significance_level is the cumulative Tracy-Widom probability (1 - alpha).
    All variants center each asset by default before estimating covariance.
    """

    def __init__(self, returns: ArrayLike, significance_level: float = 0.95) -> None:
        values = np.asarray(returns)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2:
            raise ValueError("returns must have shape (assets, times), with at least two times")
        if np.iscomplexobj(values):
            raise ValueError("returns must be real")

        values = np.array(values, dtype=float, copy=True)
        if not np.isfinite(values).all():
            raise ValueError("returns must contain only finite values")
        if not 0 < significance_level < 1:
            raise ValueError("significance_level must be in (0, 1)")

        self._returns = values
        self._significance_level = significance_level
        self._loadings: np.ndarray | None = None
        self._residual_covariance: np.ndarray | None = None

    @property
    def num_assets(self) -> int:
        return int(self._returns.shape[0])

    @property
    def num_time(self) -> int:
        return int(self._returns.shape[1])

    @property
    def aspect_ratio(self) -> float:
        return self.num_assets / self.num_time

    @fitted_property
    def loadings(self) -> np.ndarray | None:
        return self._loadings

    @fitted_property
    def residual_covariance(self) -> np.ndarray | None:
        return self._residual_covariance

    @fitted_property
    def num_factors(self) -> int:
        return int(self.loadings.shape[1])

    @fitted_property
    def covariance(self) -> np.ndarray:
        return self.loadings @ self.loadings.T + self.residual_covariance

    def fit(
        self,
        *,
        systematic_estimator: SystematicEstimatorFactory | None = None,
        center: bool = True,
    ) -> Self:
        """
        Fit the residual covariance and use the selected systematic estimator for each fit.
        """

        returns = center_returns(self._returns) if center else self._returns
        if systematic_estimator is None:
            systematic_estimator = partial(
                SystematicEstimator, significance_level=self._significance_level
            )

    def fit(
        self,
        *,
        systematic_estimator: SystematicEstimatorFactory | None = None,
        center: bool = True,
    ) -> Self:
        """
        Fit the residual covariance and use the selected systematic estimator for each fit.
        """

        returns = center_returns(self._returns) if center else self._returns
        if systematic_estimator is None:
            systematic_estimator = partial(
                SystematicEstimator, significance_level=self._significance_level
            )

        residual_covariance = self._estimate_residual_covariance(returns, systematic_estimator)
        loadings = self._fit_systematic_loadings(returns, residual_covariance, systematic_estimator)
        self._loadings = loadings
        self._residual_covariance = residual_covariance
        return self

    @abstractmethod
    def _estimate_residual_covariance(
        self, returns: np.ndarray, systematic_estimator: SystematicEstimatorFactory
    ) -> np.ndarray: ...

    def _fit_systematic_loadings(
        self,
        returns: np.ndarray,
        residual_covariance: np.ndarray,
        systematic_estimator: SystematicEstimatorFactory,
    ) -> np.ndarray:
        diagonal = residual_covariance.diagonal()
        eigenvectors = None
        if np.count_nonzero(residual_covariance) == np.count_nonzero(diagonal):
            if not np.any(diagonal):
                return np.empty((self.num_assets, 0))

            scales = np.sqrt(diagonal)[:, None]
            whitened_returns = returns / scales
        else:
            eigenvalues, eigenvectors = np.linalg.eigh(residual_covariance)
            if np.any(eigenvalues <= 0):
                raise ValueError("residual covariance must be positive definite")

            scales = np.sqrt(eigenvalues)[:, None]
            whitened_returns = eigenvectors @ ((eigenvectors.T @ returns) / scales)

        loadings = systematic_estimator(whitened_returns).fit().loadings
        if (
            loadings.ndim != 2
            or loadings.shape[0] != self.num_assets
            or not np.isfinite(loadings).all()
        ):
            raise ValueError("systematic estimators must return finite (assets, factors) loadings")
        if eigenvectors is None:
            return scales * loadings
        return eigenvectors @ (scales * (eigenvectors.T @ loadings))


class MPBulkEstimator(ResidualEstimator):
    """
    Estimate an isotropic residual covariance by fitting the positive MP bulk.
    """

    def __init__(
        self,
        returns: ArrayLike,
        significance_level: float = 0.95,
        quantile_bounds: tuple[float, float] = (0.1, 0.9),
    ) -> None:
        super().__init__(returns, significance_level)
        lower, upper = quantile_bounds
        if not 0 < lower < upper < 1:
            raise ValueError("quantile_bounds must satisfy 0 < lower < upper < 1")
        self._quantile_bounds = (lower, upper)

    @fitted_property
    def residual_variance(self) -> float:
        return float(self.residual_covariance[0, 0])

    @override
    def _estimate_residual_covariance(
        self, returns: np.ndarray, systematic_estimator: SystematicEstimatorFactory
    ) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            try:
                eigenvalues = sample_eigenvalues(returns)
            except np.linalg.LinAlgError as error:
                raise ValueError("could not decompose the sample covariance") from error
        if not np.isfinite(eigenvalues).all():
            raise ValueError("returns produce a nonfinite sample spectrum")

        tolerance = np.finfo(float).eps * max(returns.shape) * eigenvalues[0]
        positive = eigenvalues[eigenvalues > tolerance]
        rank = positive.size
        if rank == 0:
            return np.zeros((self.num_assets, self.num_assets))

        probabilities = 1 - (np.arange(rank) + 0.5) / rank
        lower, upper = self._quantile_bounds
        bulk = (probabilities >= lower) & (probabilities <= upper)
        if not np.any(bulk):
            raise ValueError("quantile_bounds contain no positive-spectrum plotting positions")

        quantiles = mp_positive_quantiles(probabilities[bulk], self.aspect_ratio)
        variance = (quantiles @ positive[bulk]) / (quantiles @ quantiles)
        return variance * np.eye(self.num_assets)


class _IterativeResidualEstimator(ResidualEstimator):
    def __init__(
        self,
        returns: ArrayLike,
        significance_level: float,
        *,
        damping: float,
        tolerance: float,
        max_iterations: int,
    ) -> None:
        super().__init__(returns, significance_level)
        if not 0 < damping <= 1:
            raise ValueError("damping must be in (0, 1]")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")

        self._damping = damping
        self._tolerance = tolerance
        self._max_iterations = max_iterations

    @abstractmethod
    def _regularize(self, covariance: np.ndarray) -> np.ndarray: ...

    @override
    def _estimate_residual_covariance(
        self, returns: np.ndarray, systematic_estimator: SystematicEstimatorFactory
    ) -> np.ndarray:
        scaled_returns = returns / np.sqrt(self.num_time)
        with np.errstate(over="ignore", invalid="ignore"):
            sample_covariance = scaled_returns @ scaled_returns.T
        if not np.isfinite(sample_covariance).all():
            raise ValueError("returns produce a nonfinite sample covariance")

        residual_covariance = self._regularize(sample_covariance)
        for _ in range(self._max_iterations):
            loadings = self._fit_systematic_loadings(
                returns, residual_covariance, systematic_estimator
            )
            candidate = self._regularize(sample_covariance - loadings @ loadings.T)
            updated = (1 - self._damping) * residual_covariance + self._damping * candidate

            scale = np.max(np.abs(residual_covariance))
            relative_change = np.linalg.norm(
                (updated - residual_covariance) / scale
            ) / np.linalg.norm(residual_covariance / scale)
            residual_covariance = updated
            if relative_change < self._tolerance:
                break

        return residual_covariance


class HeterogeneousRMTResidualEstimator(_IterativeResidualEstimator):
    """
    Estimate a diagonal residual covariance with each variance floored independently.
    """

    def __init__(
        self,
        returns: ArrayLike,
        significance_level: float = 0.95,
        variance_floor: float = 1e-8,
        damping: float = 1.0,
        tolerance: float = 1e-6,
        max_iterations: int = 100,
    ) -> None:
        super().__init__(
            returns,
            significance_level,
            damping=damping,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        if not np.isfinite(variance_floor) or variance_floor <= 0:
            raise ValueError("variance_floor must be finite and positive")
        self._variance_floor = variance_floor

    @override
    def _regularize(self, covariance: np.ndarray) -> np.ndarray:
        return np.diag(np.maximum(covariance.diagonal(), self._variance_floor))


class GeneralizedRMTResidualEstimator(_IterativeResidualEstimator):
    """
    Estimate a residual covariance using a caller-supplied regularization operator.

    The regularizer maps a symmetric covariance estimate to a finite, symmetric
    positive-definite matrix of the same shape. Its input can be indefinite.
    """

    def __init__(
        self,
        returns: ArrayLike,
        regularizer: Callable[[np.ndarray], ArrayLike],
        significance_level: float = 0.95,
        damping: float = 1.0,
        tolerance: float = 1e-6,
        max_iterations: int = 100,
    ) -> None:
        super().__init__(
            returns,
            significance_level,
            damping=damping,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        self._regularizer = regularizer

    @override
    def _regularize(self, covariance: np.ndarray) -> np.ndarray:
        result = np.asarray(self._regularizer(covariance.copy()))
        if result.shape != covariance.shape or np.iscomplexobj(result):
            raise ValueError("regularizer must return a real matrix with the input shape")

        result = np.asarray(result, dtype=float)
        if not np.isfinite(result).all():
            raise ValueError("regularizer must return a finite matrix")
        if not np.allclose(result, result.T, rtol=0, atol=1e-12 * np.max(np.abs(result))):
            raise ValueError("regularizer must return a symmetric matrix")

        result = 0.5 * result + 0.5 * result.T
        try:
            np.linalg.cholesky(result)
        except np.linalg.LinAlgError as error:
            raise ValueError("regularizer must return a positive-definite matrix") from error

        return result
