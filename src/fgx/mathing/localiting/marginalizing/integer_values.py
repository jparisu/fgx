"""Detect features whose values are a short range of integers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any

MAX_INTEGER_VALUES = 25
"""Most integers a range may hold to be studied value by value."""


def integer_values(values: ndarray, max_count: int = MAX_INTEGER_VALUES) -> ndarray | None:
    """Return every integer from the minimum to the maximum of whole-number values.

    An integer feature (months, weekdays, counts) is best studied at each of its
    values, with one bin per value. This holds while its range is short: a long
    one is studied like any numerical feature.

    Args:
        values: One-dimensional array of finite real values.
        max_count: Most integers the range may hold.

    Returns:
        The float array ``min, min + 1, ..., max`` when every value is a whole
        number and the range holds at most ``max_count`` integers; ``None``
        otherwise.

    Raises:
        ValueError: If ``values`` is empty, not one-dimensional or not finite,
            or ``max_count`` is below ``1``.

    Examples:
        >>> import numpy as np
        >>> integer_values(np.array([3, 1, 2, 1]))
        array([1., 2., 3.])
        >>> integer_values(np.array([0.5, 1.0])) is None
        True
    """
    if max_count < 1:
        raise ValueError("max_count must be at least 1")
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must contain only finite values")
    if not np.all(array == np.round(array)):
        return None
    lower, upper = float(array.min()), float(array.max())
    if upper - lower + 1 > max_count:
        return None
    return np.arange(lower, upper + 1, dtype=float)
