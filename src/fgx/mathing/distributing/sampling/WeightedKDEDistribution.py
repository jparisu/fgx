"""Weighted kernel density estimation distribution."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from fgx.mathing.distributing.sampling.KDEDistribution import KDEDistribution
from fgx.mathing.locating.kernelling.Kernel import Kernel


class WeightedKDEDistribution(KDEDistribution):
    """Represent a weighted one-dimensional kernel density estimate."""

    def __init__(
        self,
        points: ArrayLike,
        weights: ArrayLike,
        kernel: Kernel | None = None,
        max_weight: float | None = None,
    ) -> None:
        """Store the weighted KDE inputs and comparison weight scale."""
        super().__init__(points=points, kernel=kernel, weights=weights)
        observed_max_weight = float(np.max(self.weights))
        resolved_max_weight = observed_max_weight if max_weight is None else max_weight
        if resolved_max_weight < observed_max_weight:
            raise ValueError("WeightedKDEDistribution max_weight must be at least the maximum observed weight.")
        self._max_weight = resolved_max_weight

    @property
    def max_weight(self) -> float:
        """Return the comparison weight scale for the weighted distribution."""
        return self._max_weight
