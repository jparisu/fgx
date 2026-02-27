"""Discrete weighted sampling distribution."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from fgx.mathing.distributing.sampling.WeightedSamplingDistribution import WeightedSamplingDistribution
from fgx.mathing.limits import close_enough
from fgx.mathing.randoming.RandomGenerator import RandomGenerator
from fgx.utilizing.decorating.cache import cache_method


class DeltaWeightedSamplingDistribution(WeightedSamplingDistribution):
    """Weighted distribution with all mass on observed sample points."""

    @cache_method
    def pdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return point masses at observed values."""
        x_arr = np.asarray(x, dtype=float)
        results = np.zeros_like(x_arr, dtype=float)
        for i, value in enumerate(x_arr):
            hits = close_enough(self._unique_values, value)
            results[i] = float(np.sum(self._probabilities[hits]))
        return results

    @cache_method
    def cdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return cumulative mass function."""
        x_arr = np.asarray(x, dtype=float)
        results = np.zeros_like(x_arr, dtype=float)
        cumulative_probs = np.cumsum(self._probabilities)
        for i, value in enumerate(x_arr):
            idx = np.searchsorted(self._unique_values, value, side="right") - 1
            if idx >= 0:
                results[i] = float(cumulative_probs[idx])
        return results

    @cache_method
    def maximum_pdf(self) -> float:
        """Return the largest point mass."""
        return float(np.max(self._probabilities))

    def random_sample(self, n: int = 1, rng: RandomGenerator | None = None) -> NDArray[np.floating]:
        """Draw random samples according to sample weights."""
        if n < 1:
            raise ValueError("n must be >= 1")
        generator = rng or RandomGenerator()
        sampled = generator.choices(seq=self._samples.tolist(), weights=self._weights.tolist(), k=n, replace=True)
        return np.asarray(sampled, dtype=float)
