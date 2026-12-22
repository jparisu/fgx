"""Weighted kernel-density empirical distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.distributing.sampling import _shared
from fgx.mathing.distributing.sampling.KDEDistribution import KDEDistribution

if TYPE_CHECKING:
    from numpy import ndarray

    from fgx.mathing.localiting.kerneling import DegeneratedKernel
else:
    ndarray = Any
    DegeneratedKernel = Any


class WeightedKDEDistribution(KDEDistribution):
    """Kernel-density distribution with per-sample weights.

    Weighted densities, cumulative probabilities, and summary statistics use
    the provided non-negative sample weights after normalizing them by their
    total mass.
    """

    def __init__(self, samples: ndarray, kernel: DegeneratedKernel, weights: ndarray) -> None:
        """Initialize the distribution.

        Args:
            samples: One-dimensional samples or an ``(n, d)`` sample matrix.
            kernel: Kernel whose bandwidth matches the sample dimension.
            weights: Non-negative finite weight per sample, not all zero.

        Raises:
            TypeError: If ``kernel`` is not a :class:`DegeneratedKernel`.
            ValueError: If the samples or the weights are invalid.
        """
        super().__init__(samples=samples, kernel=kernel)
        self._sample_weights = _shared.coerce_weights(
            weights,
            n_samples=self._sample_matrix.shape[0],
        )

    @property
    def weights(self) -> ndarray:
        """Return the stored sample weights."""
        return np.asarray(self._sample_weights, dtype=float).copy()

    def max_weight(self) -> float:
        """Return the largest configured sample weight.

        Returns:
            The maximum of :attr:`weights`.
        """
        return _shared.max_weight(self._sample_weights)
