"""Uniform box-kernel locality implementation."""

from __future__ import annotations

from fgx.mathing.localiting.kerneling.DegeneratedKernel import DegeneratedKernel


class UniformKernel(DegeneratedKernel):
    """Locality computed from the uniform box-kernel formula.

    The applied kernel is ``K(d) = 0.5`` for ``d <= 1`` and ``0`` otherwise,
    with final locality scaled by ``|H|^(-1/2)``.
    """

    def _apply(self, distance: float) -> float:
        """Apply the constant box-kernel value on the unit support interval."""
        if distance > 1.0:
            return 0.0
        return 0.5

    def _max_locality(self) -> float:
        """Return the normalized maximum uniform kernel locality."""
        return 0.5

    def min_locality(self) -> float:
        """Return the minimum uniform kernel locality.

        Returns:
            ``0.0`` (outside the unit support).
        """
        return 0.0
