"""Epanechnikov kernel locality implementation."""

from __future__ import annotations

from fgx.mathing.localiting.kerneling.DegeneratedKernel import DegeneratedKernel


class EpanechnikovKernel(DegeneratedKernel):
    """Locality computed from the Epanechnikov kernel formula.

    The applied kernel is ``K(d) = 0.75 * (1 - d^2)`` for ``d <= 1`` and
    ``0`` otherwise, with final locality scaled by ``|H|^(-1/2)``.
    """

    def _apply(self, distance: float) -> float:
        """Apply ``0.75 * (1 - d^2)`` on the unit support interval."""
        if distance > 1.0:
            return 0.0
        return 0.75 * (1.0 - distance**2)

    def _max_locality(self) -> float:
        """Return the normalized maximum Epanechnikov kernel locality."""
        return 0.75

    def min_locality(self) -> float:
        """Return the minimum Epanechnikov kernel locality.

        Returns:
            ``0.0`` (outside the unit support).
        """
        return 0.0
