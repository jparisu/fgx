"""Epanechnikov locality kernel."""

from __future__ import annotations

# pylint: disable=invalid-name
import numpy as np
from numpy.typing import NDArray

from fgx.mathing.locating.kernelling.Kernel import Kernel


class EpanechnikovKernel(Kernel):
    """Apply the Epanechnikov kernel to normalized point distances."""

    def _apply_kernel(self, normalized_distance: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return Epanechnikov locality weights for the given distances.

        Args:
            normalized_distance: Distance values produced by the bandwidth.

        Returns:
            Epanechnikov kernel weights for each distance.
        """
        return np.clip(1.0 - np.square(normalized_distance), a_min=0.0, a_max=None)
