"""Base class for sample-driven distributions."""

from __future__ import annotations

from abc import ABC

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fgx.mathing.distributing.Distribution import Distribution
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class SamplingDistribution(Distribution, ABC):
    """Provide shared data and weighting helpers for sample-based distributions."""

    def __init__(self, points: ArrayLike, weights: ArrayLike | None = None) -> None:
        """Store validated one-dimensional points and optional weights."""
        self._points = self._coerce_points(points)
        self._weights = self._coerce_weights(weights)
        self._probabilities = self._weights / np.sum(self._weights)

    @property
    def points(self) -> NDArray[np.float64]:
        """Return the original one-dimensional sample points."""
        return self._points.copy()

    @property
    def weights(self) -> NDArray[np.float64]:
        """Return the stored non-negative point weights."""
        return self._weights.copy()

    @property
    def sample_size(self) -> int:
        """Return the number of observed sample points."""
        return int(self._points.shape[0])

    @property
    def effective_sample_size(self) -> float:
        """Return the effective sample size induced by the stored weights."""
        weight_sum = float(np.sum(self._weights))
        squared_weight_sum = float(np.sum(np.square(self._weights)))
        return (weight_sum * weight_sum) / squared_weight_sum

    def _resolve_sample_size(self, sample_size: int | None) -> float:
        """Return the requested sample size or the observed effective sample size."""
        if sample_size is None:
            return self.effective_sample_size
        if sample_size <= 0:
            raise ValueError("Sampling distributions require a strictly positive sample_size.")
        return float(sample_size)

    def _draw_indices(
        self,
        size: int,
        generator: RandomGenerator | None = None,
    ) -> list[int]:
        """Return random point indices drawn from the stored weights."""
        if size <= 0:
            raise ValueError("Sampling distributions require a strictly positive size.")
        resolved_generator = RandomGenerator() if generator is None else generator
        return resolved_generator.choices(range(self.sample_size), weights=self._weights.tolist(), k=size)

    @staticmethod
    def _coerce_points(points: ArrayLike) -> NDArray[np.float64]:
        """Return validated one-dimensional points."""
        point_array = np.asarray(points, dtype=float)
        if point_array.ndim != 1 or point_array.size == 0:
            raise ValueError("Sampling distributions require a non-empty one-dimensional point array.")
        return point_array

    def _coerce_weights(self, weights: ArrayLike | None) -> NDArray[np.float64]:
        """Return validated non-negative weights."""
        if weights is None:
            return np.ones(self._points.shape[0], dtype=float)
        weight_array = np.asarray(weights, dtype=float)
        if weight_array.ndim != 1 or weight_array.shape[0] != self._points.shape[0]:
            raise ValueError("Sampling distribution weights must match the one-dimensional point array.")
        if np.any(weight_array < 0.0):
            raise ValueError("Sampling distribution weights must be non-negative.")
        if not np.any(weight_array > 0.0):
            raise ValueError("Sampling distribution weights must contain at least one positive value.")
        return weight_array
