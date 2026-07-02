"""Silverman bandwidth helpers for locality-related discretization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_sample_matrix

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
    samples = coerce_sample_matrix(data, min_samples=2)
    sample_count = samples.shape[0]
    return np.asarray(
        1.06 * np.std(samples, axis=0, ddof=1) * sample_count ** (-1.0 / 5.0),
        dtype=float,
    )
