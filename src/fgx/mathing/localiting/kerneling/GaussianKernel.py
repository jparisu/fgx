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
    final locality is ``|H|^(-1/2) K(d)`` with the Mahalanobis distance
    ``d^2 = (x - x')^T H^(-1) (x - x')``.

    For one studied feature (``|S| = 1``) this is exactly the paper's Gaussian
    kernel ``K_H(x, x') = det(H)^(-1/2) (2 pi)^(-|S|/2)
    exp(-1/2 (x - x')^T H^(-1) (x - x'))`` (unnumbered equation after the
    l-PDP estimator, paper Eq. (7)). For ``|S| > 1`` it keeps the
    one-dimensional constant ``(2 pi)^(-1/2)``, which differs from the paper
    by a constant factor that cancels in the l-PDP; use
    :class:`~fgx.mathing.localiting.kerneling.NormalizedGaussianKernel.NormalizedGaussianKernel`
    for the paper's normalization in any dimension.
    """

    def _apply(self, distance: float) -> float:
        """Apply ``exp(-d^2 / 2) / sqrt(2 * pi)`` to the scaled distance.

        Args:
            distance: Non-negative scaled distance ``d``.

        Returns:
            The kernel value before bandwidth scaling.
        """
        return exp(-(distance**2) / 2.0) / sqrt(2.0 * pi)

    def _apply_array(self, distances: ndarray) -> ndarray:
        """Apply the Gaussian formula to an array of scaled distances.

        Args:
            distances: Array of non-negative scaled distances.

        Returns:
            Kernel values with the same shape, before bandwidth scaling.
        """
        array = np.asarray(distances, dtype=float)
        return np.asarray(np.exp(-(array**2) / 2.0) / sqrt(2.0 * pi), dtype=float)

    def _max_locality(self) -> float:
        """Return the normalized maximum Gaussian kernel locality."""
        return 1.0 / sqrt(2.0 * pi)

    def min_locality(self) -> float:
        """Return the minimum Gaussian kernel locality.

        Returns:
            ``0.0``.
        """
        return 0.0
