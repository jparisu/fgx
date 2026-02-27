"""
Module for mathematical operations and utilities.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def as_1d(a: Sequence[float] | NDArray[np.floating]) -> NDArray[np.floating]:
    """
    Convert a sequence or array to a 1-D NumPy array.
    """
    arr = np.asarray(a)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim > 1:
        return arr.reshape(-1)
    return arr


def check_1d_xy(x: NDArray[np.floating], y: NDArray[np.floating], cls: str, throw: bool = True) -> bool:
    """
    Check if x and y are valid NDArray of the same shape.
    """
    if x.shape != y.shape:
        if throw:
            raise ValueError(f"{cls}: x and y must have the same shape; got {x.shape} vs {y.shape}")
        return False

    if x.ndim != 1 or y.ndim != 1:
        if throw:
            raise ValueError(f"{cls}: x and y must be 1-D arrays")
        return False

    return True
