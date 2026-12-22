"""Silverman bandwidth helpers for locality-related discretization."""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_sample_matrix

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


def silverman_bandwidth(data: ndarray, dimensions: int | None = None) -> ndarray:
    """Return per-dimension Silverman bandwidths (kernel widths) for sample data.

    Implements Silverman's diagonal rule of thumb used by the paper for the
    l-PDP kernel (unnumbered equation after the l-PDP estimator, paper
    Eq. (7))::

        h_j = (4 / ((d + 2) * n)) ** (1 / (d + 4)) * s_j

    where ``s_j`` is the sample standard deviation (``ddof=1``) of column
    ``j``, ``n`` the number of samples and ``d`` the number of jointly
    smoothed dimensions (the paper's ``|S|``). For ``d = 1`` the factor is
    ``(4 / (3 n)) ** (1 / 5) ~= 1.06 n ** (-1 / 5)``.

    The returned values are standard-deviation-scale widths ``h_j``; a
    :class:`~fgx.mathing.localiting.kerneling.Bandwidth.Bandwidth` stores
    their squares (``H_jj = h_j ** 2``). A constant column returns exactly
    ``0.0``: the caller decides how to repair it (see
    :meth:`Bandwidth.from_silverman
    <fgx.mathing.localiting.kerneling.Bandwidth.Bandwidth.from_silverman>`).

    Args:
        data: One-dimensional samples or an ``(n_samples, n_features)``
            matrix with at least two finite rows.
        dimensions: Number of jointly smoothed dimensions ``d``. ``None``
            (default) uses the number of columns of ``data``. Pass ``1`` to
            apply the univariate rule to every column independently.

    Returns:
        Float array of shape ``(n_features,)`` with one width per column.

    Raises:
        TypeError: If ``dimensions`` is neither ``None`` nor an integer.
        ValueError: If ``data`` has fewer than two rows, more than two
            dimensions or non-finite values, or ``dimensions`` is lower
            than ``1``.

    Examples:
        >>> import numpy as np
        >>> data = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
        >>> widths = silverman_bandwidth(data, dimensions=1)
        >>> bool(widths[0] > 0.0), float(widths[1])
        (True, 0.0)
    """
    samples = coerce_sample_matrix(data, min_samples=2)
    sample_count = samples.shape[0]
    dimension = samples.shape[1] if dimensions is None else _validate_dimensions(dimensions)

    factor = (4.0 / ((dimension + 2.0) * sample_count)) ** (1.0 / (dimension + 4.0))
    deviations = np.std(samples, axis=0, ddof=1)
    constant = np.ptp(samples, axis=0) == 0.0
    deviations = np.where(constant, 0.0, deviations)
    return np.asarray(factor * deviations, dtype=float)


def _validate_dimensions(dimensions: object) -> int:
    """Return ``dimensions`` as a positive ``int``."""
    if isinstance(dimensions, bool) or not isinstance(dimensions, Integral):
        raise TypeError("dimensions must be None or an integer")
    value = int(dimensions)
    if value < 1:
        raise ValueError(f"dimensions must be at least 1, got {value}")
    return value
