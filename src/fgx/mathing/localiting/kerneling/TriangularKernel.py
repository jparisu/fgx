"""Triangular kernel locality implementation."""

from __future__ import annotations

from fgx.mathing.localiting.kerneling.DegeneratedKernel import DegeneratedKernel


class TriangularKernel(DegeneratedKernel):
    """Locality computed from the triangular kernel formula.

    The applied kernel is ``K(d) = 1 - d`` for ``d <= 1`` and ``0``
    otherwise, with final locality scaled by ``|H|^(-1/2)``.
    """

    def _apply(self, distance: float) -> float:
        """Apply ``1 - d`` on the unit support interval."""
        if distance > 1.0:
            return 0.0
        return 1.0 - distance

    def _max_locality(self) -> float:
        """Return the normalized maximum triangular kernel locality."""
        return 1.0

    def min_locality(self) -> float:
        """Return the minimum triangular kernel locality.

        Returns:
            ``0.0`` (outside the unit support).
        """
        return 0.0
