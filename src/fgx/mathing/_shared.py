"""Numeric coercion helpers shared across the ``fgx.mathing`` subpackages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


def coerce_point(point: ndarray) -> np.ndarray:
    """Return a point as a one-dimensional float array.

    Args:
        point: Scalar or array-like point; multi-dimensional inputs are
            flattened.

    Returns:
        The flattened float point.
    """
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

    Returns:
        The ``(n_samples, n_features)`` float matrix.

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


def coerce_reference_matrix(references: ndarray, dimension: int) -> np.ndarray:
    """Return reference rows as a two-dimensional ``(n, dimension)`` float array.

    A one-dimensional input is read as consecutive rows of ``dimension``
    values (so ``n`` scalars for ``dimension == 1``, or a single row when it
    holds exactly ``dimension`` values). Non-finite values are kept: each
    locality decides how to score them.

    Args:
        references: Reference rows, one-dimensional or ``(n, dimension)``.
        dimension: Number of components of each row.

    Returns:
        The reference matrix.

    Raises:
        ValueError: If ``references`` cannot be read as rows of
            ``dimension`` values.
    """
    matrix = np.asarray(references, dtype=float)
    if matrix.ndim == 1 and dimension > 0 and matrix.size % dimension == 0:
        matrix = matrix.reshape(-1, dimension)
    if matrix.ndim != 2 or matrix.shape[1] != dimension:
        raise ValueError("references must be a matrix matching the point dimension")
    return matrix
