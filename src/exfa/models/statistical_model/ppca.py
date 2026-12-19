from __future__ import annotations

import numpy as np


def estimate_ppca(returns: np.ndarray, num_factors: int) -> tuple[np.ndarray, float]:
    """
    Estimate fixed-rank PPCA loadings and isotropic residual variance from prepared returns.
    """

    num_assets, num_times = returns.shape
    if not 1 <= num_factors < min(num_assets, num_times):
        raise ValueError("Expected 1 <= num_factors < min(num_assets, num_times)")

    left_vectors, singular_values, _ = np.linalg.svd(returns, full_matrices=False)
    eigenvalues = singular_values**2 / num_times
    retained = eigenvalues[:num_factors]
    residual_variance = max(
        float((np.sum(eigenvalues) - np.sum(retained)) / (num_assets - num_factors)),
        0.0,
    )
    loadings = left_vectors[:, :num_factors] * np.sqrt(
        np.maximum(retained - residual_variance, 0.0)
    )
    return loadings, residual_variance
