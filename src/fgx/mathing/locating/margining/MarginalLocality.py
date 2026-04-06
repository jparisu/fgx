"""Bin-based marginal locality definitions."""

from __future__ import annotations

from collections.abc import Sequence

# pylint: disable=invalid-name
import numpy as np
from numpy.typing import ArrayLike, NDArray


class MarginalLocality:
    """Describe an N-dimensional bin partition for marginal locality."""

    def __init__(
        self,
        bins: int | Sequence[int] | None = None,
        ranges: Sequence[tuple[float, float]] | None = None,
        edges: Sequence[Sequence[float]] | None = None,
    ) -> None:
        """Store and validate the bin partition configuration.

        Args:
            bins: Bin counts per dimension for equal-width partitions.
            ranges: Closed bounds per dimension for equal-width partitions.
            edges: Explicit bin edges per dimension for custom partitions.

        Raises:
            ValueError: If the partition definition is incomplete or invalid.
        """
        self._edges = self._build_edges(bins=bins, ranges=ranges, edges=edges)
        self._dimension = len(self._edges)

    @property
    def edges(self) -> tuple[NDArray[np.float64], ...]:
        """Return the validated edge arrays for each partition dimension."""
        return tuple(dimension_edges.copy() for dimension_edges in self._edges)

    @property
    def dimension(self) -> int:
        """Return the number of partition dimensions."""
        return self._dimension

    def locate(self, points: ArrayLike) -> NDArray[np.int64]:
        """Return the bin index per feature for each provided point.

        Args:
            points: Point or batch of points using the last axis as features.

        Returns:
            Bin indices per feature, with `-1` for out-of-range coordinates.
        """
        point_array = self._coerce_points(points)
        locations = np.empty(point_array.shape, dtype=np.int64)

        for dimension, dimension_edges in enumerate(self._edges):
            values = point_array[..., dimension]
            indices = np.searchsorted(dimension_edges, values, side="right") - 1
            upper_index = dimension_edges.shape[0] - 2
            indices = np.where(values == dimension_edges[-1], upper_index, indices)
            outside = (values < dimension_edges[0]) | (values > dimension_edges[-1])
            locations[..., dimension] = np.where(outside, -1, indices)

        return locations

    def shares_bin(
        self,
        left: ArrayLike,
        right: ArrayLike | None = None,
    ) -> bool | NDArray[np.bool_]:
        """Return whether left and right points fall in the same marginal bin.

        Args:
            left: Left-hand point or batch of points.
            right: Right-hand point or batch of points. When omitted, zeros are used.

        Returns:
            Whether each point pair falls in the same bin across every feature.
        """
        left_array = self._coerce_points(left)
        right_array = np.zeros_like(left_array) if right is None else self._coerce_points(right)
        left_array, right_array = np.broadcast_arrays(left_array, right_array)
        left_locations = self.locate(left_array)
        right_locations = self.locate(right_array)
        valid = (left_locations >= 0) & (right_locations >= 0)
        shared = np.all(valid & (left_locations == right_locations), axis=-1)
        return bool(shared) if shared.ndim == 0 else shared

    def _build_edges(
        self,
        bins: int | Sequence[int] | None,
        ranges: Sequence[tuple[float, float]] | None,
        edges: Sequence[Sequence[float]] | None,
    ) -> tuple[NDArray[np.float64], ...]:
        """Build the normalized edge arrays for each dimension.

        Args:
            bins: Bin counts per dimension.
            ranges: Bounds per dimension for equal-width bins.
            edges: Explicit per-dimension edges.

        Returns:
            One validated edge array per dimension.

        Raises:
            ValueError: If the partition definition is invalid.
        """
        if edges is not None:
            if len(edges) == 0:
                raise ValueError("Custom marginal edges cannot be empty.")
            return tuple(self._validate_edges(np.asarray(dimension_edges, dtype=float)) for dimension_edges in edges)

        if bins is None or ranges is None:
            raise ValueError("MarginalLocality requires either explicit edges or both bins and ranges.")

        if len(ranges) == 0:
            raise ValueError("MarginalLocality ranges cannot be empty.")

        if isinstance(bins, int):
            bin_counts = [bins] * len(ranges)
        else:
            bin_counts = list(bins)

        if len(bin_counts) != len(ranges):
            raise ValueError("MarginalLocality bins and ranges must have the same dimensionality.")

        built_edges: list[NDArray[np.float64]] = []
        for bin_count, dimension_range in zip(bin_counts, ranges, strict=True):
            if bin_count <= 0:
                raise ValueError("MarginalLocality bin counts must be strictly positive.")
            lower, upper = dimension_range
            if upper <= lower:
                raise ValueError("MarginalLocality ranges must have an increasing lower and upper bound.")
            built_edges.append(np.linspace(lower, upper, int(bin_count) + 1, dtype=float))

        return tuple(built_edges)

    @staticmethod
    def _validate_edges(edges: NDArray[np.float64]) -> NDArray[np.float64]:
        """Validate explicit bin edges for one dimension.

        Args:
            edges: Candidate edge array.

        Returns:
            The validated edge array.

        Raises:
            ValueError: If the edges are invalid.
        """
        if edges.ndim != 1:
            raise ValueError("MarginalLocality edges must be one-dimensional per feature.")
        if edges.shape[0] < 2:
            raise ValueError("MarginalLocality edges need at least two values per feature.")
        if np.any(np.diff(edges) <= 0.0):
            raise ValueError("MarginalLocality edges must be strictly increasing.")
        return edges

    def _coerce_points(self, points: ArrayLike) -> NDArray[np.float64]:
        """Convert points into arrays that match the partition dimension.

        Args:
            points: Point or batch of points.

        Returns:
            A NumPy array whose last axis matches the partition dimension.

        Raises:
            ValueError: If the point dimensionality is incompatible.
        """
        point_array = np.asarray(points, dtype=float)
        if point_array.ndim == 0:
            if self._dimension != 1:
                raise ValueError("Scalar points require a one-dimensional marginal locality.")
            return point_array.reshape(1)
        if point_array.shape[-1] != self._dimension:
            raise ValueError(f"Expected points with {self._dimension} features, received shape {point_array.shape}.")
        return point_array
