"""Normalized Gaussian kernel that integrates to 1 in any dimension."""

from __future__ import annotations

from math import pi

from fgx.mathing.localiting.kerneling.GaussianKernel import GaussianKernel
from fgx.mathing.localiting.kerneling.Kernel import Kernel


class NormalizedGaussianKernel(GaussianKernel, Kernel):
    """Gaussian kernel normalized to integrate to 1 over the point space.

    This is the paper's default l-PDP kernel (unnumbered equation after the
    l-PDP estimator, paper Eq. (7))::

        K_H(x, x') = det(H)^(-1/2) (2 pi)^(-|S|/2)
                     exp(-1/2 (x - x')^T H^(-1) (x - x'))

    with ``|S|`` the point dimension, i.e. the density of
    ``N(x', H)`` evaluated at ``x``. Used as ``K_HS`` in the product-kernel KDE
    of ``p(x)`` (paper Eq. (6)), its sum over the instances is the
    normalization factor ``K_{x_S} ~= N p(x_S)``.

    The degenerated :class:`GaussianKernel` applies the one-dimensional constant
    ``(2 * pi)^(-1/2)`` to the scalar scaled distance, which under-normalizes a
    ``d``-dimensional density. This kernel multiplies that value by
    ``(2 * pi)^(-(d - 1) / 2)`` so the full density becomes
    ``|H|^(-1/2) (2 * pi)^(-d/2) exp(-d^2 / 2)`` and integrates to 1. In one
    dimension the extra factor is ``1.0``.
    """

    def _density_normalization(self, dimension: int) -> float:
        """Return ``(2 * pi)^(-(dimension - 1) / 2)``.

        Args:
            dimension: Point dimension ``d``.

        Returns:
            The factor that completes the ``(2 pi)^(-d/2)`` constant.
        """
        return float((2.0 * pi) ** (-(dimension - 1) / 2.0))
