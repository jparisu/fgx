"""Weighted histogram-based sampling distribution."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from fgx.mathing.distributing.sampling.HistogramDistribution import HistogramDistribution
from fgx.mathing.locating.margining.MarginalLocality import MarginalLocality


class WeightedHistogramDistribution(HistogramDistribution):
    """Represent a weighted one-dimensional histogram distribution."""

    def __init__(
        self,
        points: ArrayLike,
        weights: ArrayLike,
        locality: MarginalLocality,
        max_weight: float | None = None,
    ) -> None:
        """Store the weighted histogram inputs and comparison weight scale."""
        super().__init__(points=points, locality=locality, weights=weights)
        observed_max_weight = float(np.max(self.weights))
        resolved_max_weight = observed_max_weight if max_weight is None else max_weight
        if resolved_max_weight < observed_max_weight:
            raise ValueError("WeightedHistogramDistribution max_weight must be at least the maximum observed weight.")
        self._max_weight = resolved_max_weight

    @property
    def max_weight(self) -> float:
        """Return the comparison weight scale for the weighted distribution."""
        return self._max_weight
