"""Shared definitions and helpers for marginal locality behavior options."""

from __future__ import annotations

from enum import StrEnum
from math import floor, isinf, isnan

import numpy as np


class DimensionIndependence(StrEnum):
    """Policies to combine per-dimension locality values."""

    ADDITION = "addition"
    MULTIPLICATION = "multiplication"


class Limits(StrEnum):
    """Policies for handling values outside configured bin limits."""

    ZERO = "zero"
    LAST = "last"
    EXTENDED = "extended"


def assign_bin(value: float, limits: np.ndarray, mode: Limits) -> int | None:
    """Return the bin index for ``value`` under the selected boundary mode.

    Args:
        value: Coordinate to assign.
        limits: Sorted breakpoints of one dimension (``n_bins + 1`` values).
        mode: Out-of-range policy: ``ZERO`` returns ``None`` outside the
            limits, ``LAST`` clamps to the first/last bin and ``EXTENDED``
            continues the first/last bin width beyond the limits.

    Returns:
        The bin index, or ``None`` when ``value`` has no bin (outside the
        limits in ``ZERO`` mode, ``nan`` in any mode, or an infinite value in
        ``EXTENDED`` mode).
    """
    lower = float(limits[0])
    upper = float(limits[-1])
    n_bins = limits.size - 1

    if isnan(value):
        return None
    if mode == Limits.ZERO and (value < lower or value > upper):
        return None
    if mode == Limits.EXTENDED and isinf(value):
        return None

    if mode == Limits.LAST:
        clamped = min(max(value, lower), upper)
        return assign_in_range(clamped, limits)

    if mode == Limits.EXTENDED:
        if lower <= value <= upper:
            return assign_in_range(value, limits)
        if value < lower:
            left_width = float(limits[1] - limits[0])
            if left_width <= 0.0:
                return -1
            return int(floor((value - lower) / left_width))

        right_width = float(limits[-1] - limits[-2])
        if right_width <= 0.0:
            return n_bins
        return n_bins + int(floor((value - upper) / right_width))

    return assign_in_range(value, limits)


def assign_in_range(value: float, limits: np.ndarray) -> int:
    """Return the in-range bin index for a value within ``limits``.

    Args:
        value: Coordinate inside ``[limits[0], limits[-1]]``.
        limits: Sorted breakpoints of one dimension.

    Returns:
        The bin index, clamped to ``[0, n_bins - 1]`` (the upper limit belongs
        to the last bin).
    """
    n_bins = limits.size - 1
    index = int(np.searchsorted(limits, value, side="right") - 1)
    if index < 0:
        return 0
    if index >= n_bins:
        return n_bins - 1

    return index


def assign_bins(
    values: np.ndarray, limits: np.ndarray, mode: Limits
) -> tuple[np.ndarray, np.ndarray]:
    """Return the bin index of every value (vectorized :func:`assign_bin`).

    Args:
        values: One-dimensional array of coordinates of one dimension.
        limits: Sorted breakpoints of that dimension (``n_bins + 1`` values).
        mode: Out-of-range policy (see :func:`assign_bin`).

    Returns:
        A pair ``(indices, valid)`` of arrays shaped like ``values``.
        ``indices[k]`` equals ``assign_bin(values[k], limits, mode)`` wherever
        ``valid[k]`` is ``True``; where ``assign_bin`` returns ``None``,
        ``valid[k]`` is ``False`` and ``indices[k]`` is ``0``.
    """
    array = np.asarray(values, dtype=float)
    lower = float(limits[0])
    upper = float(limits[-1])
    n_bins = limits.size - 1

    valid = ~np.isnan(array)
    if mode == Limits.ZERO:
        valid &= (array >= lower) & (array <= upper)
    elif mode == Limits.EXTENDED:
        valid &= np.isfinite(array)
    safe = np.where(valid, array, lower)

    if mode == Limits.LAST:
        safe = np.clip(safe, lower, upper)
    indices = np.clip(np.searchsorted(limits, safe, side="right") - 1, 0, n_bins - 1)

    if mode == Limits.EXTENDED:
        below = safe < lower
        above = safe > upper
        left_width = float(limits[1] - limits[0])
        right_width = float(limits[-1] - limits[-2])
        if left_width <= 0.0:
            below_indices = np.full(array.shape, -1, dtype=float)
        else:
            below_indices = np.floor((safe - lower) / left_width)
        if right_width <= 0.0:
            above_indices = np.full(array.shape, n_bins, dtype=float)
        else:
            above_indices = n_bins + np.floor((safe - upper) / right_width)
        indices = np.where(below, below_indices, np.where(above, above_indices, indices))

    return np.where(valid, indices, 0).astype(np.int64), valid
