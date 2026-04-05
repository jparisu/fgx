"""Base class for kernel-based locality weight calculators."""

from __future__ import annotations

from abc import ABC, abstractmethod

# pylint: disable=arguments-differ,invalid-name
import numpy as np
from numpy.typing import ArrayLike, NDArray

from fgx.mathing.locating.kernelling.Bandwidth import Bandwidth
from fgx.mathing.locating.Locality import Locality


class Kernel(Locality, ABC):
    """Calculate locality weights between points with a bandwidth-scaled kernel."""

    def __init__(self, bandwidth: Bandwidth | float | ArrayLike | None = None) -> None:
        """Store an optional default bandwidth for future calls.

        Args:
            bandwidth: Default bandwidth used when calls omit one.
        """
        self._bandwidth = self._coerce_bandwidth(bandwidth)

    @property
    def bandwidth(self) -> Bandwidth | None:
        """Return the default bandwidth configured for the kernel.

        Returns:
            The stored default bandwidth, if any.
        """
        return self._bandwidth

    def apply(
        self,
        left: float | ArrayLike,
        right: float | ArrayLike | None = None,
        bandwidth: Bandwidth | float | ArrayLike | None = None,
    ) -> float | NDArray[np.float64]:
        """Return the locality weight between left and right.

        Args:
            left: Left-hand point or batch of points.
            right: Right-hand point or batch of points. When omitted, zeros are used.
            bandwidth: Optional call-time bandwidth override.

        Returns:
            The locality weight for each point pair.
        """
        normalized_distance = np.asarray(
            self.distance(left=left, right=right, bandwidth=bandwidth),
            dtype=float,
        )
        weights = self._apply_kernel(normalized_distance)
        return float(weights) if weights.ndim == 0 else weights

    def distance(
        self,
        left: float | ArrayLike,
        right: float | ArrayLike | None = None,
        bandwidth: Bandwidth | float | ArrayLike | None = None,
    ) -> float | NDArray[np.float64]:
        """Return the normalized distance between left and right.

        Args:
            left: Left-hand point or batch of points.
            right: Right-hand point or batch of points. When omitted, zeros are used.
            bandwidth: Optional call-time bandwidth override.

        Returns:
            The normalized distance before kernel weighting.

        Raises:
            ValueError: If no bandwidth is available.
        """
        resolved_bandwidth = self._resolve_bandwidth(bandwidth)
        left_array = np.asarray(left, dtype=float)
        right_array = np.zeros_like(left_array) if right is None else np.asarray(right, dtype=float)
        difference = left_array - right_array
        normalized_distance = resolved_bandwidth.normalized_distance(difference)
        return float(normalized_distance) if normalized_distance.ndim == 0 else normalized_distance

    @classmethod
    def _coerce_bandwidth(cls, bandwidth: Bandwidth | float | ArrayLike | None) -> Bandwidth | None:
        """Convert optional bandwidth inputs into a Bandwidth instance.

        Args:
            bandwidth: Optional bandwidth representation.

        Returns:
            A normalized Bandwidth instance or None.
        """
        if bandwidth is None:
            return None
        if isinstance(bandwidth, Bandwidth):
            return bandwidth
        return Bandwidth(bandwidth)

    def _resolve_bandwidth(self, bandwidth: Bandwidth | float | ArrayLike | None) -> Bandwidth:
        """Return the effective bandwidth for a kernel evaluation.

        Args:
            bandwidth: Optional call-time bandwidth.

        Returns:
            The bandwidth used for the current evaluation.

        Raises:
            ValueError: If neither a call-time nor constructor bandwidth exists.
        """
        resolved_bandwidth = self._coerce_bandwidth(bandwidth)
        if resolved_bandwidth is None:
            resolved_bandwidth = self._bandwidth
        if resolved_bandwidth is None:
            raise ValueError("A bandwidth must be provided either at construction or call time.")
        return resolved_bandwidth

    @abstractmethod
    def _apply_kernel(self, normalized_distance: NDArray[np.float64]) -> NDArray[np.float64]:
        """Transform normalized distances into locality weights.

        Args:
            normalized_distance: Distance values produced by the bandwidth.

        Returns:
            Kernel-locality weights for each normalized distance.
        """
