from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, Self

import numpy as np
from numpy.typing import ArrayLike

from exfa.models.rfm import fitted_property
from exfa.rmt.marchenko_pastur import mp_edges
from exfa.simulations.distributions import TracyWidomDistribution


class SystematicComponentEstimator(Protocol):
    """
    Fit systematic loadings in whitened asset coordinates.
    """

    def fit(self) -> Self: ...

    @property
    def loadings(self) -> np.ndarray: ...


type SystematicEstimatorFactory = Callable[[np.ndarray], SystematicComponentEstimator]


class SystematicEstimator:
    """
    Estimate the systematic component of whitened returns.

    Rows are assets and columns are observations. The significance_level
    argument is the cumulative Tracy-Widom probability (1 - alpha).
    """

    def __init__(self, whitened_returns: ArrayLike, significance_level: float = 0.95) -> None:
        returns = np.asarray(whitened_returns)
        if returns.ndim != 2 or returns.size == 0:
            raise ValueError("whitened_returns must have nonempty shape (assets, times)")
        if np.iscomplexobj(returns):
            raise ValueError("whitened_returns must be real")

        returns = np.array(returns, dtype=float, copy=True)
        if not np.isfinite(returns).all():
            raise ValueError("whitened_returns must contain only finite values")
        if not 0 < significance_level < 1:
            raise ValueError("significance_level must be in (0, 1)")

        self._returns = returns
        self._level = significance_level
        self._loadings: np.ndarray | None = None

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
        """
        Corrected factor loadings in whitened coordinates, with one column per factor.
        """

        return self._loadings

    @fitted_property
    def num_factors(self) -> int:
        return int(self.loadings.shape[1])

    @fitted_property
    def covariance(self) -> np.ndarray:
        """
        Systematic covariance in whitened coordinates.
        """

        return self.loadings @ self.loadings.T

    def fit(self) -> Self:
        scaled_returns = self._returns / np.sqrt(self.num_time)
        with np.errstate(over="ignore", invalid="ignore"):
            sample_covariance = scaled_returns @ scaled_returns.T
        if not np.isfinite(sample_covariance).all():
            raise ValueError("whitened_returns produce a nonfinite sample covariance")

        eigenvalues, eigenvectors = np.linalg.eigh(sample_covariance)
        eigenvalues = eigenvalues[::-1]
        eigenvectors = eigenvectors[:, ::-1]

        gamma = self.aspect_ratio
        sqrt_gamma = np.sqrt(gamma)
        _, upper_edge = mp_edges(gamma)
        edge_scale = (
            self.num_time ** (-2 / 3) * (1 + sqrt_gamma) ** (4 / 3) * gamma ** (-1 / 6)
        )
        quantile = TracyWidomDistribution(beta=1).compute_raw_quantiles(self._level)
        critical_eigenvalue = upper_edge + edge_scale * max(0.0, quantile)
        retained = eigenvalues > critical_eigenvalue

        # Factor the discriminant around the upper edge to avoid cancellation.
        edge_distance = eigenvalues[retained] - upper_edge
        discriminant_root = np.sqrt(edge_distance) * np.sqrt(edge_distance + 4 * sqrt_gamma)
        spikes = sqrt_gamma + edge_distance / 2 + discriminant_root / 2
        squared_overlaps = (1 - (sqrt_gamma / spikes) ** 2) / (1 + gamma / spikes)
        self._loadings = eigenvectors[:, retained] * np.sqrt(spikes * squared_overlaps)

        return self
