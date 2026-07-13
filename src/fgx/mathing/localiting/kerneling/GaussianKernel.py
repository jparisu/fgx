"""Gaussian kernel locality implementation."""

from __future__ import annotations

from math import exp, pi, sqrt
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.localiting.kerneling.DegeneratedKernel import DegeneratedKernel

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class GaussianKernel(DegeneratedKernel):
    """Locality computed from the Gaussian kernel formula.

    The normalized kernel is ``K(d) = exp(-d^2 / 2) / sqrt(2 * pi)``, and the
    final locality is ``|H|^(-1/2) K(d)``.
    """

    def _apply(self, distance: float) -> float:
        """Apply ``exp(-d^2 / 2) / sqrt(2 * pi)`` to the scaled distance."""
        return exp(-(distance**2) / 2.0) / sqrt(2.0 * pi)

    def _apply_array(self, distances: ndarray) -> ndarray:
        """Apply the Gaussian formula to an array of scaled distances."""
        array = np.asarray(distances, dtype=float)
        return np.exp(-(array**2) / 2.0) / sqrt(2.0 * pi)

    def _max_locality(self) -> float:
        """Return the normalized maximum Gaussian kernel locality."""
        return 1.0 / sqrt(2.0 * pi)

    def min_locality(self) -> float:
        """Return the minimum Gaussian kernel locality."""
        return 0.0
