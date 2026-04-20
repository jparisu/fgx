"""Kernel-based locality primitives for distance-aware neighborhood weighting.

The :mod:`fgx.mathing.localiting.kerneling` package extends the base locality
interfaces with kernel-density-estimation style locality functions. It exposes
an immutable :class:`Bandwidth` matrix wrapper, the abstract :class:`Kernel`
base class, and four concrete kernels whose locality scores are derived from
the Mahalanobis-style distance between two points:

- :class:`GaussianKernel`
- :class:`EpanechnikovKernel`
- :class:`UniformKernel`
- :class:`TriangularKernel`
"""

from fgx.mathing.localiting.kerneling.Bandwidth import Bandwidth
from fgx.mathing.localiting.kerneling.EpanechnikovKernel import EpanechnikovKernel
from fgx.mathing.localiting.kerneling.GaussianKernel import GaussianKernel
from fgx.mathing.localiting.kerneling.Kernel import Kernel
from fgx.mathing.localiting.kerneling.TriangularKernel import TriangularKernel
from fgx.mathing.localiting.kerneling.UniformKernel import UniformKernel

__all__ = [
    "Bandwidth",
    "EpanechnikovKernel",
    "GaussianKernel",
    "Kernel",
    "TriangularKernel",
    "UniformKernel",
]
