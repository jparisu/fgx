"""
Module for mathematical limits and extreme values.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

"""Extreme values for bandwidth matrices."""
EXTREME_BANDWIDTH_VALUE = 1e16

"""Relative and absolute tolerance for floating-point comparisons."""
REL_TOL = 1e-12
ABS_TOL = 1e-16


def close_enough(a: Any, b: Any, rel_tol: float = REL_TOL, abs_tol: float = ABS_TOL) -> NDArray[np.bool_] | np.bool_:
    """
    Determine if two floating-point numbers are close enough to be considered equal.

    Args:
        a (float): First number.
        b (float): Second number.
        rel_tol (float): Relative tolerance.
        abs_tol (float): Absolute tolerance.

    Returns:
        bool: True if the numbers are close enough, False otherwise.
    """
    return np.isclose(a, b, rtol=rel_tol, atol=abs_tol)
