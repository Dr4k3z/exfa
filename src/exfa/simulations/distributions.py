from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import ClassVar, Self, overload, override

import numpy as np
from scipy import special, stats
from scipy.optimize import brentq
from TracyWidom import TracyWidom

type QuantileProbabilities = float | Sequence[float] | np.ndarray


def _validate_quantile_probabilities(probabilities: QuantileProbabilities) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Quantile probabilities must be finite and in [0, 1]")
    return values


def _compute_student_t_quantiles(probabilities: np.ndarray, dof: float) -> np.ndarray:
    scale = np.sqrt((dof - 2) / dof)
    return np.asarray(stats.t.ppf(probabilities, df=dof, scale=scale))


@dataclass(frozen=True, slots=True, kw_only=True)
class Distribution(ABC):
    """
    Distribution with standardized base innovations.

    By default:
        E[Z_t] = 0
        Cov(Z_t) = I_n

    An affine transformation produces a new instance of the
    same distribution, without modifying the original.
    """

    _root: np.ndarray | None = field(default=None, repr=False, compare=False)
    _mean: np.ndarray | None = field(default=None, repr=False, compare=False)

    @staticmethod
    def _validate_covariance(
        covariance: np.ndarray,
    ) -> np.ndarray:
        covariance = np.array(covariance, dtype=float, copy=True)

        if (
            covariance.ndim != 2
            or covariance.shape[0] != covariance.shape[1]
            or covariance.size == 0
        ):
            raise ValueError("Covariance must be a nonempty square matrix")

        if not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T):
            raise ValueError("Covariance must be finite and symmetric")

        return (covariance + covariance.T) / 2

    @abstractmethod
    def _sample_standardized(
        self,
        shape: tuple[int, int],
        rng: np.random.Generator,
    ) -> np.ndarray: ...

    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        raise NotImplementedError(f"{type(self).__name__} does not implement quantiles")

    @overload
    def compute_quantiles(self, probabilities: float) -> float: ...

    @overload
    def compute_quantiles(
        self, probabilities: Sequence[float] | np.ndarray
    ) -> float | np.ndarray: ...

    def compute_quantiles(self, probabilities: QuantileProbabilities) -> float | np.ndarray:
        """
        Return inverse CDF values at probabilities in [0, 1].

        Scalar and zero-dimensional inputs return a float. Other inputs return
        an array with the same shape as the probabilities.
        For a transformed distribution, the transformation must be one-dimensional.
        """

        values = _validate_quantile_probabilities(probabilities)
        if self._root is None:
            quantiles = self._compute_standardized_quantiles(values)
        else:
            if self._root.shape != (1, 1):
                raise ValueError("Quantiles require a one-dimensional transformation")

            assert self._mean is not None
            scale = self._root[0, 0]
            location = self._mean[0]
            if scale == 0:
                quantiles = np.full(values.shape, location)
            else:
                quantiles = location + scale * self._compute_standardized_quantiles(values)

        return float(quantiles) if values.ndim == 0 else quantiles

    def sample(
        self,
        shape: tuple[int, int],
        rng: np.random.Generator,
    ) -> np.ndarray:
        n, T = shape

        if n < 1 or T < 1:
            raise ValueError("Sample dimensions must be positive")

        Z = self._sample_standardized(shape, rng)

        if self._root is None:
            return Z

        if n != self._root.shape[0]:
            raise ValueError("Sample dimension does not match covariance")

        assert self._mean is not None
        return self._root @ Z + self._mean[:, None]

    def affine_transformation(
        self,
        covariance: np.ndarray,
        mean: np.ndarray | None = None,
    ) -> Self:
        """
        Return the distribution of A @ X + mean,
        where A is the symmetric square root of covariance.

        For a standardized distribution, the resulting
        covariance is exactly covariance.
        """

        covariance = self._validate_covariance(covariance)

        eigenvalues, U = np.linalg.eigh(covariance)

        tolerance = 1e-10 * max(1.0, float(np.max(np.abs(eigenvalues))))

        if eigenvalues[0] < -tolerance:
            raise ValueError("Covariance must be positive semidefinite")

        A = (U * np.sqrt(np.maximum(eigenvalues, 0))) @ U.T

        n = A.shape[0]
        mu = np.zeros(n) if mean is None else np.array(mean, dtype=float, copy=True)

        if mu.shape != (n,) or not np.isfinite(mu).all():
            raise ValueError("Mean must be a finite vector of length n")

        if self._root is None:
            root = A
            location = mu
        else:
            if self._root.shape != A.shape:
                raise ValueError("Incompatible transformation dimensions")

            assert self._mean is not None
            root = A @ self._root
            location = A @ self._mean + mu

        return replace(self, _root=root, _mean=location)

    def moments(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        if n < 1:
            raise ValueError("Dimension must be positive")

        if self._root is None:
            return np.zeros(n), np.eye(n)

        if self._root.shape != (n, n):
            raise ValueError("Incompatible distribution dimension")

        assert self._mean is not None
        return self._mean.copy(), self._root @ self._root.T


@dataclass(frozen=True, slots=True)
class GaussianDistribution(Distribution):
    @override
    def _sample_standardized(
        self, shape: tuple[int, int], rng: np.random.Generator
    ) -> np.ndarray:
        return rng.standard_normal(shape)

    @override
    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        return np.asarray(special.ndtri(probabilities))


@dataclass(frozen=True, slots=True)
class TStudentDistribution(Distribution):
    dof: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.dof) or self.dof <= 2:
            raise ValueError("dof must be finite and greater than 2")

    @override
    def _sample_standardized(
        self, shape: tuple[int, int], rng: np.random.Generator
    ) -> np.ndarray:
        Z = rng.standard_t(self.dof, size=shape)
        return Z * np.sqrt((self.dof - 2) / self.dof)

    @override
    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        return _compute_student_t_quantiles(probabilities, self.dof)


@dataclass(frozen=True, slots=True)
class LaplaceDistribution(Distribution):
    @override
    def _sample_standardized(
        self, shape: tuple[int, int], rng: np.random.Generator
    ) -> np.ndarray:
        return rng.laplace(0, 1 / np.sqrt(2), size=shape)

    @override
    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        return np.asarray(stats.laplace.ppf(probabilities, scale=1 / np.sqrt(2)))


@dataclass(frozen=True, slots=True)
class UniformDistribution(Distribution):
    @override
    def _sample_standardized(
        self, shape: tuple[int, int], rng: np.random.Generator
    ) -> np.ndarray:
        return rng.uniform(-np.sqrt(3), np.sqrt(3), size=shape)

    @override
    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        return np.asarray(np.sqrt(3) * (2 * probabilities - 1))


@dataclass(frozen=True, slots=True)
class RademacherDistribution(Distribution):
    @override
    def _sample_standardized(
        self, shape: tuple[int, int], rng: np.random.Generator
    ) -> np.ndarray:
        return 2.0 * rng.integers(0, 2, size=shape) - 1.0

    @override
    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        return np.where(probabilities <= 0.5, -1.0, 1.0)


@dataclass(frozen=True, slots=True)
class GammaDistribution(Distribution):
    concentration: float = 2.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.concentration) or self.concentration <= 0:
            raise ValueError("concentration must be positive")

    @override
    def _sample_standardized(
        self, shape: tuple[int, int], rng: np.random.Generator
    ) -> np.ndarray:
        k = self.concentration
        Z = rng.gamma(shape=k, scale=1.0, size=shape)
        return (Z - k) / np.sqrt(k)

    @override
    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        k = self.concentration
        return np.asarray((special.gammaincinv(k, probabilities) - k) / np.sqrt(k))


@dataclass(frozen=True, slots=True)
class GaussianMixtureDistribution(Distribution):
    tail_probability: float = 0.05
    tail_scale: float = 5.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.tail_probability) or not (0 < self.tail_probability < 1):
            raise ValueError("tail_probability must be in (0, 1)")

        if not np.isfinite(self.tail_scale) or self.tail_scale <= 1:
            raise ValueError("tail_scale must be greater than 1")

    @override
    def _sample_standardized(
        self, shape: tuple[int, int], rng: np.random.Generator
    ) -> np.ndarray:
        large = rng.random(shape) < self.tail_probability
        scales = np.where(large, self.tail_scale, 1.0)

        return rng.standard_normal(shape) * scales / self._raw_standard_deviation

    @property
    def _raw_standard_deviation(self) -> float:
        return float(
            np.hypot(
                np.sqrt(1 - self.tail_probability),
                np.sqrt(self.tail_probability) * self.tail_scale,
            )
        )

    @override
    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        log_main_weight = np.log1p(-self.tail_probability)
        log_tail_weight = np.log(self.tail_probability)
        standard_deviation = self._raw_standard_deviation
        main_scale = 1 / standard_deviation
        tail_scale = self.tail_scale / standard_deviation

        def compute_quantile(probability: float) -> float:
            tail_probability = min(probability, 1 - probability)
            if tail_probability == 0:
                return -float("inf") if probability == 0 else float("inf")
            if probability == 0.5:
                return 0.0

            log_probability = np.log(tail_probability)

            def subtract_log_probability(value: float) -> float:
                log_cdf = np.logaddexp(
                    log_main_weight + special.log_ndtr(value / main_scale),
                    log_tail_weight + special.log_ndtr(value / tail_scale),
                )
                return float(log_cdf - log_probability)

            lower = float(2 * tail_scale * special.ndtri(tail_probability))
            quantile = float(brentq(subtract_log_probability, lower, 0))
            return quantile if probability < 0.5 else -quantile

        return np.array([compute_quantile(p) for p in probabilities.flat]).reshape(
            probabilities.shape
        )


@dataclass(frozen=True, slots=True)
class EllipticalStudentTDistribution(Distribution):
    dof: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.dof) or self.dof <= 2:
            raise ValueError("dof must be finite and greater than 2")

    @override
    def _sample_standardized(
        self, shape: tuple[int, int], rng: np.random.Generator
    ) -> np.ndarray:
        _, T = shape

        scales = np.sqrt((self.dof - 2) / rng.chisquare(self.dof, size=T))

        return rng.standard_normal(shape) * scales[None, :]

    @override
    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        return _compute_student_t_quantiles(probabilities, self.dof)


@cache
def _create_tracy_widom(beta: int) -> TracyWidom:
    return TracyWidom(beta=beta)


@dataclass(frozen=True, slots=True)
class TracyWidomDistribution(Distribution):
    """
    Tracy-Widom innovations for beta 1, 2, or 4.

    Samples and simulation quantiles have zero mean and unit variance.
    Raw quantiles use the TracyWidom library's scaling convention.
    """

    beta: int = 1

    # Bornemann (2010), Table 2, using the backend's scaling convention.
    _raw_moments: ClassVar[dict[int, tuple[float, float]]] = {
        1: (-1.206533574582, 1.607781034581),
        2: (-1.771086807411, 0.813194792833),
        4: (-2.306884893241, 0.517723720773),
    }

    def __post_init__(self) -> None:
        if self.beta not in self._raw_moments:
            raise ValueError("beta must be 1, 2, or 4")

    @overload
    def compute_raw_quantiles(self, probabilities: float) -> float: ...

    @overload
    def compute_raw_quantiles(
        self, probabilities: Sequence[float] | np.ndarray
    ) -> float | np.ndarray: ...

    def compute_raw_quantiles(
        self, probabilities: QuantileProbabilities
    ) -> float | np.ndarray:
        """
        Return Tracy–Widom quantiles on the original random matrix scale.
        """

        values = _validate_quantile_probabilities(probabilities)
        quantiles = self._compute_raw_quantiles(values)
        return float(quantiles) if values.ndim == 0 else quantiles

    def _compute_raw_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        quantiles = np.where(probabilities == 0, -np.inf, np.inf)
        distribution = _create_tracy_widom(self.beta)
        lower_probability, upper_probability = distribution.cdf([-5.0, 3.0])
        central = (probabilities >= lower_probability) & (probabilities <= upper_probability)
        if np.any(central):
            quantiles[central] = distribution.cdfinv(probabilities[central])

        # Solve against the CDF in the tails, where the backend's inverse can return NaN.
        lower_tail = (probabilities > 0) & (probabilities < lower_probability)
        upper_tail = (probabilities < 1) & (probabilities > upper_probability)

        def subtract_probability(value: float, probability: float) -> float:
            return float(distribution.cdf(value)) - probability

        for mask, lower, upper in ((lower_tail, -40.0, -5.0), (upper_tail, 3.0, 30.0)):
            quantiles[mask] = [
                brentq(subtract_probability, lower, upper, args=(probability,))
                for probability in probabilities[mask]
            ]
        return quantiles

    @override
    def _compute_standardized_quantiles(self, probabilities: np.ndarray) -> np.ndarray:
        mean, variance = self._raw_moments[self.beta]
        return np.asarray(
            (self._compute_raw_quantiles(probabilities) - mean) / np.sqrt(variance)
        )

    @override
    def _sample_standardized(
        self, shape: tuple[int, int], rng: np.random.Generator
    ) -> np.ndarray:
        probabilities = np.maximum(rng.random(shape), np.finfo(float).eps / 2)
        return self._compute_standardized_quantiles(probabilities)
