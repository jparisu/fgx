"""Per-dimension breakpoint arrays shared by marginal locality utilities."""

from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.localiting.marginalizing.integer_values import integer_values
from fgx.mathing.localiting.silverman_bandwidth import silverman_bandwidth

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class BinLimits:
    """Store per-dimension breakpoint arrays defining equal-width bins.

    Args:
        limits: Per-dimension sorted breakpoint arrays. Each array defines
            ``n`` equal-width bins using ``n + 1`` ordered breakpoints.

    Raises:
        ValueError: If ``limits`` is empty, if any breakpoint array is not
            one-dimensional, contains fewer than two finite breakpoints, is not
            sorted, or does not represent equal-width bins.
    """

    def __init__(self, limits: list[ndarray]) -> None:
        """Initialize per-dimension breakpoint arrays."""
        self._limits = _validate_limits(limits)

    @property
    def limits(self) -> list[ndarray]:
        """Return the configured per-dimension breakpoint arrays."""
        return [limits.copy() for limits in self._limits]

    @classmethod
    def from_bins(cls, data: ndarray, n_bins: int) -> BinLimits:
        """Build equal-width breakpoint arrays with one bin count for all dimensions.

        Args:
            data: Two-dimensional sample matrix used to infer per-dimension
                ranges.
            n_bins: Number of equal-width bins created for each dimension.

        Returns:
            Breakpoints spanning each column's range with ``n_bins`` bins.

        Raises:
            ValueError: If ``data`` is not two-dimensional or if ``n_bins`` is
                not strictly positive.
        """
        if n_bins <= 0:
            raise ValueError("n_bins must be strictly positive")

        samples = _coerce_two_dimensional_data(data)
        bins_per_dim = np.full(samples.shape[1], n_bins, dtype=int)
        return cls.from_nbins(samples, bins_per_dim)

    @classmethod
    def from_nbins(cls, data: ndarray, bins_per_dim: ndarray) -> BinLimits:
        """Build equal-width breakpoint arrays with per-dimension bin counts.

        Args:
            data: Two-dimensional sample matrix used to infer per-dimension
                ranges.
            bins_per_dim: Number of bins to create for each dimension.

        Returns:
            Breakpoints spanning each column's range.

        Raises:
            ValueError: If ``data`` is not two-dimensional, if
                ``bins_per_dim`` is not one-dimensional, if its length does not
                match the number of data columns, or if it contains non-positive
                values.
        """
        samples = _coerce_two_dimensional_data(data)
        bins = np.asarray(bins_per_dim, dtype=int)
        if bins.ndim != 1:
            raise ValueError("bins_per_dim must be one-dimensional")
        if bins.size != samples.shape[1]:
            raise ValueError("bins_per_dim must have one value per data dimension")
        if np.any(bins <= 0):
            raise ValueError("bins_per_dim must contain strictly positive values")

        limits_per_dim = [
            np.linspace(
                float(np.min(samples[:, dim_index])),
                float(np.max(samples[:, dim_index])),
                int(n_bins_dim) + 1,
                dtype=float,
            )
            for dim_index, n_bins_dim in enumerate(bins)
        ]
        return cls(limits_per_dim)

    @classmethod
    def from_silverman(cls, data: ndarray) -> BinLimits:
        """Build breakpoint arrays using Silverman widths per dimension.

        Each column gets bins of the univariate Silverman width
        ``h_j = (4 / (3 n)) ** (1 / 5) * s_j`` (see
        :func:`~fgx.mathing.localiting.silverman_bandwidth.silverman_bandwidth`
        with ``dimensions=1``), starting at the column minimum; the last bin
        may overshoot the column maximum. These are the regions ``R`` of the
        paper's m-PDP (mean over the instances whose ``x_S^(i)`` lies in the
        bin ``R(x_S)``).

        A constant column (value ``v``) has no spread: only that dimension is
        repaired, with the single bin ``[v - 0.5, v + 0.5]``. Every other
        dimension keeps its Silverman bins.

        Args:
            data: Two-dimensional sample matrix used to infer per-dimension
                ranges and Silverman widths.

        Returns:
            The per-dimension Silverman breakpoints.

        Raises:
            ValueError: If ``data`` is not a valid two-dimensional sample
                matrix with at least two rows.
        """
        samples = _coerce_two_dimensional_data(data)
        widths = silverman_bandwidth(samples, dimensions=1)

        limits_per_dim: list[np.ndarray] = []
        for dim_index, width in enumerate(widths):
            lower = float(np.min(samples[:, dim_index]))
            upper = float(np.max(samples[:, dim_index]))
            if not width > 0.0:
                limits_per_dim.append(_degenerate_limits(lower))
                continue
            n_bins = max(int(ceil((upper - lower) / float(width))), 1)
            limits_per_dim.append(lower + np.arange(n_bins + 1, dtype=float) * float(width))

        return cls(limits_per_dim)

    @classmethod
    def from_silverman_bins(cls, data: ndarray) -> BinLimits:
        """Build equal-width breakpoint arrays that exactly cover the data range.

        The univariate Silverman width of each column (``dimensions=1``) sets
        the *number* of bins (``round(range / width)``, at least one); the
        breakpoints are then evenly spaced from the minimum to the maximum so
        every bin has the same width and the partition starts at the leftmost
        value and ends at the rightmost one. Unlike :meth:`from_silverman`, no
        bin overshoots the data range.

        A constant column (value ``v``) is repaired with the single bin
        ``[v - 0.5, v + 0.5]``; every other dimension is left untouched.

        Args:
            data: Two-dimensional sample matrix used to infer per-dimension
                ranges and Silverman widths.

        Returns:
            The per-dimension breakpoints.

        Raises:
            ValueError: If ``data`` is not a valid two-dimensional sample
                matrix with at least two rows.
        """
        samples = _coerce_two_dimensional_data(data)
        widths = silverman_bandwidth(samples, dimensions=1)

        limits_per_dim: list[np.ndarray] = []
        for dim_index, width in enumerate(widths):
            lower = float(np.min(samples[:, dim_index]))
            upper = float(np.max(samples[:, dim_index]))
            if not width > 0.0:
                limits_per_dim.append(_degenerate_limits(lower))
                continue
            n_bins = max(int(round((upper - lower) / float(width))), 1)
            limits_per_dim.append(np.linspace(lower, upper, n_bins + 1, dtype=float))

        return cls(limits_per_dim)

    @classmethod
    def from_integers(cls, data: ndarray) -> BinLimits:
        """Build one unit-width bin centred on each integer of each column's range.

        A column from ``a`` to ``b`` gets the breakpoints ``a - 0.5, ..., b + 0.5``,
        so every integer value lies in the middle of its own bin.

        Args:
            data: Two-dimensional sample matrix of whole numbers.

        Returns:
            The per-dimension unit-width breakpoints.

        Raises:
            ValueError: If ``data`` is not a valid two-dimensional sample
                matrix with at least two rows, or holds a value that is not a
                whole number.

        Examples:
            >>> import numpy as np
            >>> BinLimits.from_integers(np.array([[1.0], [3.0]])).limits[0]
            array([0.5, 1.5, 2.5, 3.5])
        """
        samples = _coerce_two_dimensional_data(data)
        if not np.all(samples == np.round(samples)):
            raise ValueError("data must contain only whole numbers")
        return cls(
            [
                np.arange(float(column.min()) - 0.5, float(column.max()) + 1.0, dtype=float)
                for column in samples.T
            ]
        )

    @classmethod
    def from_default(cls, data: ndarray) -> BinLimits:
        """Build the default bins of each column: integer bins or Silverman bins.

        A column of whole numbers whose range holds at most
        :data:`~fgx.mathing.localiting.marginalizing.integer_values.MAX_INTEGER_VALUES`
        integers gets one bin per integer (:meth:`from_integers`); any other
        column gets the Silverman bins of :meth:`from_silverman_bins`.

        Args:
            data: Two-dimensional sample matrix.

        Returns:
            The per-dimension breakpoints.

        Raises:
            ValueError: If ``data`` is not a valid two-dimensional sample
                matrix with at least two rows.

        Examples:
            >>> import numpy as np
            >>> data = np.array([[1.0, 0.25], [2.0, 0.5], [3.0, 1.0]])
            >>> BinLimits.from_default(data).limits[0]
            array([0.5, 1.5, 2.5, 3.5])
        """
        samples = _coerce_two_dimensional_data(data)
        limits_per_dim: list[np.ndarray] = []
        for column in samples.T:
            column_data = column.reshape(-1, 1)
            if integer_values(column) is not None:
                limits_per_dim.append(cls.from_integers(column_data).limits[0])
            else:
                limits_per_dim.append(cls.from_silverman_bins(column_data).limits[0])
        return cls(limits_per_dim)


def _degenerate_limits(value: float) -> np.ndarray:
    """Return the single unit-width bin ``[value - 0.5, value + 0.5]``."""
    return np.array([value - 0.5, value + 0.5], dtype=float)


def _coerce_two_dimensional_data(data: ndarray) -> np.ndarray:
    """Return a finite two-dimensional sample matrix."""
    samples = np.asarray(data, dtype=float)
    if samples.ndim != 2:
        raise ValueError("data must be two-dimensional")
    if samples.shape[0] < 2:
        raise ValueError("data must contain at least two samples")
    if samples.shape[1] == 0:
        raise ValueError("data must contain at least one dimension")
    if not np.all(np.isfinite(samples)):
        raise ValueError("data must contain only finite values")

    return samples


def _validate_limits(limits_per_dim: list[ndarray]) -> list[np.ndarray]:
    """Return validated per-dimension equal-width breakpoint arrays."""
    if len(limits_per_dim) == 0:
        raise ValueError("limits must contain at least one dimension")

    normalized_limits: list[np.ndarray] = []
    for dim_limits in limits_per_dim:
        limits = np.asarray(dim_limits, dtype=float)
        if limits.ndim != 1:
            raise ValueError("each limit array must be one-dimensional")
        if limits.size < 2:
            raise ValueError("each limit array must contain at least two breakpoints")
        if not np.all(np.isfinite(limits)):
            raise ValueError("limits must contain only finite values")
        if np.any(np.diff(limits) < 0.0):
            raise ValueError("limits must be sorted in ascending order")

        widths = np.diff(limits)
        if np.any(widths <= 0.0):
            raise ValueError("limits must define strictly positive bin widths")
        if not np.allclose(widths, widths[0]):
            raise ValueError("limits must define equal-width bins")

        normalized_limits.append(limits.copy())

    return normalized_limits
