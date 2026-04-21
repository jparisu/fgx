"""Marginal locality implementation based on per-dimension bins."""

from __future__ import annotations

from math import floor
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.localiting.Locality import Locality
from fgx.mathing.localiting.marginalizing._shared import (
    DimensionIndependence,
    Limits,
)
from fgx.mathing.localiting.marginalizing.BinLimits import BinLimits

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class MarginalLocality(Locality):
    """Compare two points using per-dimension discretization bins.

    The class stores one array of breakpoints per dimension. For each dimension,
    the locality contribution is ``1.0`` when both points fall in the same bin,
    and ``smoothness`` otherwise. Per-dimension contributions are then combined
    either by average (``addition``) or product (``multiplication``). Breakpoint
    arrays can be provided directly or through :class:`BinLimits`.
    """

    def __init__(
        self,
        bin_limits: list[ndarray] | BinLimits,
        smoothness: float = 0.0,
        dimension_independence: DimensionIndependence | str = DimensionIndependence.ADDITION,
        limits: Limits | str = Limits.ZERO,
    ) -> None:
        """Initialize a marginal locality with per-dimension bin limits.

        Args:
            bin_limits: Per-dimension breakpoint arrays or a
                :class:`BinLimits` instance. Each dimension defines a partition
                with ``n`` bins using ``n + 1`` ordered breakpoints.
            smoothness: Locality used when points fall in different bins.
                It must lie in ``[0.0, 1.0]``.
            dimension_independence: Per-dimension aggregation strategy.
                Valid values are ``"addition"`` and ``"multiplication"``.
            limits: Policy used for values outside configured limits. Valid
                values are ``"zero"``, ``"last"``, and ``"extended"``.

        Raises:
            ValueError: If any parameter is invalid.
        """
        if not 0.0 <= smoothness <= 1.0:
            raise ValueError("smoothness must be within [0, 1]")

        dimension_mode = DimensionIndependence(dimension_independence)
        limits_mode = Limits(limits)
        raw_bin_limits = bin_limits.limits if isinstance(bin_limits, BinLimits) else bin_limits
        validated_limits = _validate_bin_limits(raw_bin_limits)

        self._bin_limits = validated_limits
        self._smoothness = float(smoothness)
        self._dimension_independence = dimension_mode
        self._limits = limits_mode

    @property
    def bin_limits(self) -> list[ndarray]:
        """Return the configured per-dimension breakpoint arrays."""
        return [limits.copy() for limits in self._bin_limits]

    @property
    def smoothness(self) -> float:
        """Return the configured smoothness value."""
        return self._smoothness

    @property
    def dimension_independence(self) -> DimensionIndependence:
        """Return the configured per-dimension aggregation mode."""
        return self._dimension_independence

    @property
    def limits(self) -> Limits:
        """Return the configured out-of-range handling mode."""
        return self._limits

    @classmethod
    def from_bins(
        cls,
        data: ndarray,
        n_bins: int,
        smoothness: float = 0.0,
        dimension_independence: DimensionIndependence | str = DimensionIndependence.ADDITION,
        limits: Limits | str = Limits.ZERO,
    ) -> MarginalLocality:
        """Build a marginal locality with equal bin count for every dimension.

        Args:
            data: Reference sample matrix used to infer the per-dimension range.
            n_bins: Number of equal-width bins used for every dimension.
            smoothness: Locality value for different bins.
            dimension_independence: Aggregation policy across dimensions.
            limits: Out-of-range policy.

        Returns:
            A configured :class:`MarginalLocality` instance.

        Example:
            >>> import numpy as np
            >>> locality = MarginalLocality.from_bins(
            ...     data=np.array([[0.0, 0.0], [2.0, 2.0]]),
            ...     n_bins=2,
            ... )
            >>> locality.locality(np.array([0.25, 0.25]), np.array([0.75, 0.75]))
            1.0
        """
        if n_bins <= 0:
            raise ValueError("n_bins must be strictly positive")

        samples = _coerce_sample_matrix(data)
        bins_per_dim = np.full(samples.shape[1], n_bins, dtype=int)
        return cls.from_nbins(
            data=samples,
            bins_per_dim=bins_per_dim,
            smoothness=smoothness,
            dimension_independence=dimension_independence,
            limits=limits,
        )

    @classmethod
    def from_nbins(
        cls,
        data: ndarray,
        bins_per_dim: ndarray,
        smoothness: float = 0.0,
        dimension_independence: DimensionIndependence | str = DimensionIndependence.ADDITION,
        limits: Limits | str = Limits.ZERO,
    ) -> MarginalLocality:
        """Build a marginal locality with per-dimension bin counts.

        Args:
            data: Reference sample matrix used to infer the per-dimension range.
            bins_per_dim: Number of bins for each feature dimension.
            smoothness: Locality value for different bins.
            dimension_independence: Aggregation policy across dimensions.
            limits: Out-of-range policy.

        Returns:
            A configured :class:`MarginalLocality` instance.

        Example:
            >>> import numpy as np
            >>> locality = MarginalLocality.from_nbins(
            ...     data=np.array([[0.0, 0.0], [4.0, 6.0]]),
            ...     bins_per_dim=np.array([2, 3]),
            ... )
            >>> [limits.size for limits in locality.bin_limits]
            [3, 4]
        """
        samples = _coerce_sample_matrix(data)
        bins = np.asarray(bins_per_dim, dtype=int)
        if bins.ndim != 1:
            raise ValueError("bins_per_dim must be one-dimensional")
        if bins.size != samples.shape[1]:
            raise ValueError("bins_per_dim must have one value per data dimension")
        if np.any(bins <= 0):
            raise ValueError("bins_per_dim must contain strictly positive values")

        limits_per_dim: list[np.ndarray] = []
        for dim_index, n_bins_dim in enumerate(bins):
            lower = float(np.min(samples[:, dim_index]))
            upper = float(np.max(samples[:, dim_index]))
            limits_per_dim.append(np.linspace(lower, upper, int(n_bins_dim) + 1, dtype=float))

        return cls(
            bin_limits=limits_per_dim,
            smoothness=smoothness,
            dimension_independence=dimension_independence,
            limits=limits,
        )

    @classmethod
    def from_bin_limits(
        cls,
        bin_limits: BinLimits,
        smoothness: float = 0.0,
        dimension_independence: DimensionIndependence | str = DimensionIndependence.ADDITION,
        limits: Limits | str = Limits.ZERO,
    ) -> MarginalLocality:
        """Build a marginal locality from a :class:`BinLimits` instance.

        Args:
            bin_limits: Reusable per-dimension breakpoint arrays.
            smoothness: Locality value for different bins.
            dimension_independence: Aggregation policy across dimensions.
            limits: Out-of-range policy.
        """
        return cls(
            bin_limits=bin_limits,
            smoothness=smoothness,
            dimension_independence=dimension_independence,
            limits=limits,
        )

    @classmethod
    def from_distance(
        cls,
        data: ndarray,
        distance: ndarray,
        smoothness: float = 0.0,
        dimension_independence: DimensionIndependence | str = DimensionIndependence.ADDITION,
        limits: Limits | str = Limits.ZERO,
    ) -> MarginalLocality:
        """Build a marginal locality targeting per-dimension bin widths.

        For each dimension, the bin count is ``ceil(range / distance)`` with a
        lower bound of one bin.

        Args:
            data: Reference sample matrix used to infer per-dimension ranges.
            distance: Requested per-dimension bin width targets.
            smoothness: Locality value for different bins.
            dimension_independence: Aggregation policy across dimensions.
            limits: Out-of-range policy.

        Returns:
            A configured :class:`MarginalLocality` instance.

        Example:
            >>> import numpy as np
            >>> locality = MarginalLocality.from_distance(
            ...     data=np.array([[0.0], [2.5], [5.0]]),
            ...     distance=np.array([2.0]),
            ... )
            >>> locality.bin_limits[0].size
            4
        """
        samples = _coerce_sample_matrix(data)
        requested_distance = np.asarray(distance, dtype=float)
        if requested_distance.ndim != 1:
            raise ValueError("distance must be one-dimensional")
        if requested_distance.size != samples.shape[1]:
            raise ValueError("distance must have one value per data dimension")
        if np.any(requested_distance <= 0.0):
            raise ValueError("distance must contain strictly positive values")
        if not np.all(np.isfinite(requested_distance)):
            raise ValueError("distance must contain only finite values")

        ranges = np.max(samples, axis=0) - np.min(samples, axis=0)
        bins_per_dim = np.maximum(np.ceil(ranges / requested_distance).astype(int), 1)
        return cls.from_nbins(
            data=samples,
            bins_per_dim=bins_per_dim,
            smoothness=smoothness,
            dimension_independence=dimension_independence,
            limits=limits,
        )

    def locality(self, point1: ndarray, point2: ndarray) -> float:
        """Return the locality value for a pair of points.

        For each dimension, the method compares the bin index assigned to the
        point coordinates and emits either ``1.0`` (same bin) or
        :attr:`smoothness` (different bins). Final locality combines those
        values according to :attr:`dimension_independence`.
        """
        first = _coerce_point(point1)
        second = _coerce_point(point2)
        if first.shape != second.shape:
            raise ValueError("points must share the same shape")
        if first.size != len(self._bin_limits):
            raise ValueError("points must match the configured dimensionality")

        per_dim_values: list[float] = []
        for dim_index, dim_limits in enumerate(self._bin_limits):
            index1 = _assign_bin(float(first[dim_index]), dim_limits, self.limits)
            index2 = _assign_bin(float(second[dim_index]), dim_limits, self.limits)

            if index1 is None or index2 is None:
                return 0.0
            per_dim_values.append(1.0 if index1 == index2 else self.smoothness)

        values = np.asarray(per_dim_values, dtype=float)
        if self.dimension_independence == DimensionIndependence.ADDITION:
            return float(np.mean(values))

        return float(np.prod(values))

    def max_locality(self) -> float:
        """Return the maximum locality value supported by this implementation."""
        return 1.0

    def min_locality(self) -> float:
        """Return the minimum locality value supported by this implementation."""
        if self.dimension_independence == DimensionIndependence.MULTIPLICATION:
            return 0.0
        return float(self.smoothness)


def _validate_bin_limits(bin_limits: list[ndarray]) -> list[np.ndarray]:
    """Return validated and normalized per-dimension breakpoint arrays."""
    if len(bin_limits) == 0:
        raise ValueError("bin_limits must contain at least one dimension")

    normalized_limits: list[np.ndarray] = []
    for dim_limits in bin_limits:
        limits = np.asarray(dim_limits, dtype=float)
        if limits.ndim != 1:
            raise ValueError("each bin limit array must be one-dimensional")
        if limits.size < 2:
            raise ValueError("each bin limit array must contain at least two breakpoints")
        if not np.all(np.isfinite(limits)):
            raise ValueError("bin limits must contain only finite values")
        if np.any(np.diff(limits) < 0.0):
            raise ValueError("bin limits must be sorted in ascending order")

        normalized_limits.append(limits.copy())

    return normalized_limits


def _coerce_sample_matrix(data: ndarray) -> np.ndarray:
    """Return sample data as a two-dimensional ``(n_samples, n_features)`` array."""
    samples = np.asarray(data, dtype=float)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    elif samples.ndim != 2:
        raise ValueError("data must be one-dimensional or two-dimensional")
    if samples.shape[0] == 0:
        raise ValueError("data must contain at least one sample")
    if not np.all(np.isfinite(samples)):
        raise ValueError("data must contain only finite values")

    return samples


def _coerce_point(point: ndarray) -> np.ndarray:
    """Return a point as a one-dimensional float array."""
    array = np.asarray(point, dtype=float)
    if array.ndim == 0:
        return array.reshape(1)

    return array.reshape(-1)


def _assign_bin(value: float, limits: np.ndarray, mode: Limits) -> int | None:
    """Return the bin index for ``value`` under the selected boundary mode."""
    lower = float(limits[0])
    upper = float(limits[-1])
    n_bins = limits.size - 1

    if mode == Limits.ZERO and (value < lower or value > upper):
        return None

    if mode == Limits.LAST:
        clamped = min(max(value, lower), upper)
        return _assign_in_range(clamped, limits)

    if mode == Limits.EXTENDED:
        if lower <= value <= upper:
            return _assign_in_range(value, limits)
        if value < lower:
            left_width = float(limits[1] - limits[0])
            if left_width <= 0.0:
                return -1
            return int(floor((value - lower) / left_width))

        right_width = float(limits[-1] - limits[-2])
        if right_width <= 0.0:
            return n_bins
        return n_bins + int(floor((value - upper) / right_width))

    return _assign_in_range(value, limits)


def _assign_in_range(value: float, limits: np.ndarray) -> int:
    """Return the in-range bin index for a value within ``limits``."""
    n_bins = limits.size - 1
    index = int(np.searchsorted(limits, value, side="right") - 1)
    if index < 0:
        return 0
    if index >= n_bins:
        return n_bins - 1

    return index
