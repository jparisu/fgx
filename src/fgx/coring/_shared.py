"""Package-private helpers of :mod:`fgx.coring`: the locality weights of the grid."""

from __future__ import annotations

import numpy as np
from numpy import ndarray

from fgx.mathing.localiting import DeltaLocality, Locality, ProductLocality, UniformLocality
from fgx.mathing.localiting.kerneling import DegeneratedKernel
from fgx.mathing.localiting.marginalizing import MarginalLocality

# Localities whose value does not depend on the argument order, so the weights
# may loop over whichever side (grid points or instances) is shorter.
_SYMMETRIC_LOCALITIES = (DegeneratedKernel, MarginalLocality, UniformLocality, DeltaLocality)


def pairwise_weights(locality: Locality, points: ndarray, references: ndarray) -> ndarray:
    """Return the ``(G, N)`` matrix ``locality(references[n], points[g])``.

    Entry ``[g, n]`` is the weight of instance ``n`` at grid point ``g``: the
    kernel ``K_HS(x_S, x_S^(i))`` of the l-PDP estimator (paper Eq. (7)) or
    the bin indicator of the m-PDP. The locality is evaluated with its
    vectorized :meth:`Locality.localities`, one call per grid point or per
    instance (whichever is fewer, for the built-in symmetric localities); any
    other locality keeps the ``(instance, grid point)`` argument order.

    Args:
        locality: Locality over the studied features.
        points: ``(G, |S|)`` studied-feature coordinates of the grid points.
        references: ``(N, |S|)`` studied-feature coordinates of the instances.

    Returns:
        Float array of shape ``(G, N)``.
    """
    n_points = points.shape[0]
    n_references = references.shape[0]
    if n_points == 0 or n_references == 0:
        return np.empty((n_points, n_references), dtype=float)
    if is_symmetric(locality) and n_points <= n_references:
        return np.stack(
            [np.asarray(locality.localities(point, references), dtype=float) for point in points]
        )
    columns = [np.asarray(locality.localities(row, points), dtype=float) for row in references]
    return np.stack(columns, axis=1)


def is_symmetric(locality: Locality) -> bool:
    """Return whether ``locality(a, b)`` is known to equal ``locality(b, a)``.

    The built-in kernels, bins, uniform and delta localities are symmetric, and
    so is a product of symmetric factors.

    Args:
        locality: Any locality.

    Returns:
        ``True`` for a known symmetric locality, ``False`` otherwise.
    """
    if isinstance(locality, ProductLocality):
        return all(is_symmetric(factor) for factor in locality.factors)
    return isinstance(locality, _SYMMETRIC_LOCALITIES)
