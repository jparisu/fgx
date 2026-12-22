"""Abstract normalized kernel locality base class."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.localiting.kerneling.Bandwidth import Bandwidth
from fgx.mathing.localiting.kerneling.DegeneratedKernel import DegeneratedKernel

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


class Kernel(DegeneratedKernel):
    """Base class for kernels that integrate to 1 over the feature space.

    A ``Kernel`` refines :class:`DegeneratedKernel` by multiplying the
    degenerated locality with a dimension-dependent normalization constant
    (:meth:`_density_normalization`) so the resulting kernel is a proper
    probability density in the point dimension. This is the kernel type that
    should back kernel density estimation
    (:class:`~fgx.mathing.distributing.sampling.KDEDistribution.KDEDistribution`),
    where the density must integrate to 1.

    In one dimension the normalization constant is ``1.0`` and a normalized
    kernel coincides with its degenerated counterpart; the correction only
    matters for multidimensional bandwidths.
    """

    def locality(
        self,
        point1: ndarray,
        point2: ndarray,
        bandwidth: Bandwidth | None = None,
    ) -> float:
        """Return the normalized kernel locality between two points.

        Args:
            point1: First point of dimension ``d``.
            point2: Second point of dimension ``d``.
            bandwidth: Optional bandwidth overriding :attr:`bandwidth`.

        Returns:
            The degenerated locality times :meth:`_density_normalization`.
        """
        degenerated_value = super().locality(point1, point2, bandwidth)
        active_bandwidth = self.bandwidth if bandwidth is None else bandwidth
        dimension = active_bandwidth.matrix.shape[0]
        return degenerated_value * self._density_normalization(dimension)

    def localities(
        self,
        point: ndarray,
        references: ndarray,
        bandwidth: Bandwidth | None = None,
    ) -> ndarray:
        """Return normalized kernel localities of ``point`` against each row.

        Args:
            point: Point of dimension ``d``.
            references: ``(n, d)`` matrix of reference rows.
            bandwidth: Optional bandwidth overriding :attr:`bandwidth`.

        Returns:
            Float array of shape ``(n,)``.
        """
        degenerated_values = super().localities(point, references, bandwidth)
        active_bandwidth = self.bandwidth if bandwidth is None else bandwidth
        dimension = active_bandwidth.matrix.shape[0]
        return np.asarray(degenerated_values * self._density_normalization(dimension), dtype=float)

    def max_locality(self) -> float:
        """Return the maximum normalized locality under the default bandwidth.

        Returns:
            The normalized locality of two identical points.
        """
        dimension = self.bandwidth.matrix.shape[0]
        return super().max_locality() * self._density_normalization(dimension)

    @abstractmethod
    def _density_normalization(self, dimension: int) -> float:
        """Return the constant that makes the kernel integrate to 1.

        The value multiplies the degenerated locality (which already applies the
        one-dimensional kernel constant), so it must equal ``1.0`` when
        ``dimension`` is ``1``.
        """
