"""Silverman bandwidth helpers for locality-related discretization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


def silverman_bandwidth(data: ndarray) -> ndarray:
    """Return per-dimension Silverman bandwidths for sample data.

    For each dimension ``j`` the returned width is
    ``h_j = 1.06 * s_j * n^(-1/5)``, where ``s_j`` is the sample standard
    deviation of that dimension and ``n`` is the number of samples.
    """
    samples = _coerce_sample_matrix(data)
    sample_count = samples.shape[0]
    return np.asarray(
        1.06 * np.std(samples, axis=0, ddof=1) * sample_count ** (-1.0 / 5.0),
        dtype=float,
    )


def _coerce_sample_matrix(data: ndarray) -> np.ndarray:
    """Return sample data as a two-dimensional ``(n_samples, n_features)`` array."""
    samples = np.asarray(data, dtype=float)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    elif samples.ndim != 2:
        raise ValueError("data must be one-dimensional or two-dimensional")

    if samples.shape[0] < 2:
        raise ValueError("data must contain at least two samples")
    if not np.all(np.isfinite(samples)):
        raise ValueError("data must contain only finite values")

    return samples
