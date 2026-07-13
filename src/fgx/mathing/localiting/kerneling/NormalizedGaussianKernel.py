"""Normalized Gaussian kernel that integrates to 1 in any dimension."""

from __future__ import annotations

from math import pi

from fgx.mathing.localiting.kerneling.GaussianKernel import GaussianKernel
from fgx.mathing.localiting.kerneling.Kernel import Kernel


class NormalizedGaussianKernel(GaussianKernel, Kernel):
    """Gaussian kernel normalized to integrate to 1 over the point space.

    The degenerated :class:`GaussianKernel` applies the one-dimensional constant
    ``(2 * pi)^(-1/2)`` to the scalar scaled distance, which under-normalizes a
    ``d``-dimensional density. This kernel multiplies that value by
    ``(2 * pi)^(-(d - 1) / 2)`` so the full density becomes
    ``|H|^(-1/2) (2 * pi)^(-d/2) exp(-d^2 / 2)`` and integrates to 1. In one
    dimension the extra factor is ``1.0``.
    """

    def _density_normalization(self, dimension: int) -> float:
        """Return ``(2 * pi)^(-(dimension - 1) / 2)``."""
        return float((2.0 * pi) ** (-(dimension - 1) / 2.0))
