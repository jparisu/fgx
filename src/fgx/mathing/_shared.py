"""Numeric coercion helpers shared across the ``fgx.mathing`` subpackages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


def coerce_point(point: ndarray) -> np.ndarray:
    """Return a point as a one-dimensional float array."""
    array = np.asarray(point, dtype=float)
    if array.ndim == 0:
        return array.reshape(1)
    return array.reshape(-1)


def coerce_sample_matrix(
    data: ndarray,
    *,
    min_samples: int = 1,
    copy: bool = False,
) -> np.ndarray:
    """Return sample data as a two-dimensional ``(n_samples, n_features)`` array.

    Args:
        data: One-dimensional or two-dimensional sample data.
        min_samples: Minimum number of rows required (``1`` or ``2``).
        copy: When ``True``, return an independent copy of the coerced matrix.

    Raises:
        ValueError: If ``data`` has more than two dimensions, has fewer than
            ``min_samples`` rows, or contains non-finite values.
    """
    samples = np.asarray(data, dtype=float)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    elif samples.ndim != 2:
        raise ValueError("data must be one-dimensional or two-dimensional")
    if samples.shape[0] < min_samples:
        raise ValueError(f"data must contain at least {min_samples} sample(s)")
    if not np.all(np.isfinite(samples)):
        raise ValueError("data must contain only finite values")

    return samples.copy() if copy else samples
