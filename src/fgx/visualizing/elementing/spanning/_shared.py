"""Package-private helpers shared by the spanning (filled-area) elements."""

from __future__ import annotations

import numpy as np

from fgx.visualizing._shared import finite_runs


def band_polygons(
    x: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return closed polygon outlines of the band between two curves.

    Each run of consecutive positions where ``x``, ``lower`` and ``upper`` are
    all finite becomes one closed polygon (along ``upper`` forward, back along
    ``lower``, then back to the first vertex); polygons are separated by NaN.

    Args:
        x: Shared x coordinates.
        lower: One boundary curve.
        upper: The other boundary curve.

    Returns:
        ``(xs, ys)`` NaN-separated polygon vertices (empty when no run has at
        least two finite positions).
    """
    parts_x: list[np.ndarray] = []
    parts_y: list[np.ndarray] = []
    for run in finite_runs(x, lower, upper):
        parts_x.append(np.concatenate((x[run], x[run][::-1], x[run][:1], [np.nan])))
        parts_y.append(np.concatenate((upper[run], lower[run][::-1], upper[run][:1], [np.nan])))
    if not parts_x:
        return np.empty(0), np.empty(0)
    return np.concatenate(parts_x)[:-1], np.concatenate(parts_y)[:-1]
