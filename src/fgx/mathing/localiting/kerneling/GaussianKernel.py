"""Gaussian kernel locality implementation."""

from __future__ import annotations

from math import exp, pi, sqrt

from fgx.mathing.localiting.kerneling.Kernel import Kernel


class GaussianKernel(Kernel):
    """Locality computed from the Gaussian kernel formula.

    The normalized kernel is ``K(d) = exp(-d^2 / 2) / sqrt(2 * pi)``, and the
    final locality is ``|H|^(-1/2) K(d)``.
    """

    def _apply(self, distance: float) -> float:
        """Apply ``exp(-d^2 / 2) / sqrt(2 * pi)`` to the scaled distance."""
        return exp(-(distance**2) / 2.0) / sqrt(2.0 * pi)

    def _max_locality(self) -> float:
        """Return the normalized maximum Gaussian kernel locality."""
        return 1.0 / sqrt(2.0 * pi)

    def min_locality(self) -> float:
        """Return the minimum Gaussian kernel locality."""
        return 0.0
