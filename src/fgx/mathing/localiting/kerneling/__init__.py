"""Kernel-based locality primitives for distance-aware neighborhood weighting.

The :mod:`fgx.mathing.localiting.kerneling` package extends the base locality
interfaces with kernel-density-estimation style locality functions. It exposes
an immutable :class:`Bandwidth` matrix wrapper, the abstract
:class:`DegeneratedKernel` base class (unnormalized, sufficient for local-PDP
weighting), the abstract :class:`Kernel` subclass (normalized to integrate to
1, for density estimation), and concrete kernels whose locality scores are
derived from the Mahalanobis-style distance between two points:

- :class:`GaussianKernel`
- :class:`EpanechnikovKernel`
- :class:`UniformKernel`
- :class:`TriangularKernel`
- :class:`NormalizedGaussianKernel`

:class:`CyclicKernel` wraps any of them to make selected dimensions cyclic
(periodic), so distances on those dimensions take the shortest way around.
:class:`CategoricalKernel` wraps any of them to make selected dimensions
categorical, using the Aitchison-Aitken discrete kernel on those dimensions.
"""

from fgx.mathing.localiting.kerneling.Bandwidth import Bandwidth
from fgx.mathing.localiting.kerneling.CategoricalKernel import CategoricalKernel
from fgx.mathing.localiting.kerneling.CyclicKernel import CyclicKernel
from fgx.mathing.localiting.kerneling.DegeneratedKernel import DegeneratedKernel
from fgx.mathing.localiting.kerneling.EpanechnikovKernel import EpanechnikovKernel
from fgx.mathing.localiting.kerneling.GaussianKernel import GaussianKernel
from fgx.mathing.localiting.kerneling.Kernel import Kernel
from fgx.mathing.localiting.kerneling.NormalizedGaussianKernel import NormalizedGaussianKernel
from fgx.mathing.localiting.kerneling.TriangularKernel import TriangularKernel
from fgx.mathing.localiting.kerneling.UniformKernel import UniformKernel

__all__ = [
    "Bandwidth",
    "CategoricalKernel",
    "CyclicKernel",
    "DegeneratedKernel",
    "EpanechnikovKernel",
    "GaussianKernel",
    "Kernel",
    "NormalizedGaussianKernel",
    "TriangularKernel",
    "UniformKernel",
]
