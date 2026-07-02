"""Shared definitions and helpers for marginal locality behavior options."""

from __future__ import annotations

from enum import StrEnum
from math import floor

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
    """Return the bin index for ``value`` under the selected boundary mode."""
    lower = float(limits[0])
    upper = float(limits[-1])
    n_bins = limits.size - 1

    if mode == Limits.ZERO and (value < lower or value > upper):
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
    """Return the in-range bin index for a value within ``limits``."""
    n_bins = limits.size - 1
    index = int(np.searchsorted(limits, value, side="right") - 1)
    if index < 0:
        return 0
    if index >= n_bins:
        return n_bins - 1

    return index
