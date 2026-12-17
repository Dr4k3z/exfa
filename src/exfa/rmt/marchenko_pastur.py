from math import sqrt

import numpy as np
from scipy.optimize import brentq


def mp_edges(gamma: float, sigma2: float = 1.0) -> tuple[float, float]:
    """
    Endpoints of the continuous Marchenko--Pastur support.
    """

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError("sigma2 must be finite and positive")
    root = sqrt(gamma)
    return sigma2 * (1 - root) ** 2, sigma2 * (1 + root) ** 2


def mp_density(x: np.ndarray, gamma: float, sigma2: float = 1.0) -> np.ndarray:
    """
    Continuous MP density (excluding the zero atom when gamma > 1).
    """

    x = np.asarray(x, dtype=float)
    lo, hi = mp_edges(gamma, sigma2)
    density = np.zeros_like(x)
    mask = (x > 0) & (x > lo) & (x < hi)
    density[mask] = np.sqrt((hi - x[mask]) * (x[mask] - lo)) / (
        2 * np.pi * gamma * sigma2 * x[mask]
    )
    return density


def mp_positive_quantiles(probabilities: np.ndarray, gamma: float) -> np.ndarray:
    """
    Compute unit-variance Marchenko–Pastur quantiles conditional on positive eigenvalues.
    """

    lower, upper = mp_edges(gamma)
    probabilities = np.asarray(probabilities, dtype=float)
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("probabilities must be finite and in [0, 1]")

    # Integrate in the coordinate x = 1 + gamma - 2*sqrt(gamma)*cos(angle).
    root = sqrt(gamma)
    half_span = 2 * root
    normalization = 2 * max(1.0, gamma) / np.pi

    def subtract_probability(angle: float, probability: float) -> float:
        if angle == np.pi:
            return 1 - probability

        sine = np.sin(angle / 2)
        cosine = np.cos(angle / 2)
        # Evaluate the difference of the two angles directly to preserve precision.
        angle_difference = 2 * np.arctan2(
            2 * min(1.0, root) * sine * cosine,
            abs(1 - root) * cosine**2 + (1 + root) * sine**2,
        )
        integral = (
            np.sin(angle) / half_span
            + (2 * min(1.0, gamma) * angle - abs(1 - gamma) * angle_difference) / half_span**2
        )
        return float(normalization * integral - probability)

    quantiles = np.where(probabilities == 0, lower, upper)
    interior = (probabilities > 0) & (probabilities < 1)
    angles = np.array(
        [
            brentq(subtract_probability, 0, np.pi, args=(probability,))
            for probability in probabilities[interior]
        ]
    )
    quantiles[interior] = lower + 2 * half_span * np.sin(angles / 2) ** 2
    return quantiles


def quarter_circle_density(s: np.ndarray, sigma2: float = 1.0) -> np.ndarray:
    """
    Limiting singular-value density of X/sqrt(T) for n/T -> 1.
    """

    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError("sigma2 must be finite and positive")
    s = np.asarray(s, dtype=float)
    density = np.zeros_like(s)
    mask = (s >= 0) & (s <= 2 * np.sqrt(sigma2))
    density[mask] = np.sqrt(4 * sigma2 - s[mask] ** 2) / (np.pi * sigma2)
    return density
