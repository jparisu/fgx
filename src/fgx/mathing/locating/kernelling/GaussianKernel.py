"""Gaussian locality kernel."""

from __future__ import annotations

# pylint: disable=invalid-name
import numpy as np
from numpy.typing import NDArray

from fgx.mathing.locating.kernelling.Kernel import Kernel


class GaussianKernel(Kernel):
    """Apply the Gaussian kernel to normalized point distances."""

    def _apply_kernel(self, normalized_distance: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Gaussian locality weights for the given distances.

        Args:
            normalized_distance: Distance values produced by the bandwidth.

        Returns:
            Gaussian kernel weights for each distance.
        """
        return np.exp(-0.5 * np.square(normalized_distance))
