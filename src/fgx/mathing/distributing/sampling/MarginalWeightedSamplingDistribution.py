"""Marginal-bin weighted sampling distribution."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from fgx.mathing.distributing.sampling.WeightedSamplingDistribution import WeightedSamplingDistribution
from fgx.mathing.localiting.MarginalDivision import MarginalDivision
from fgx.mathing.randoming.RandomGenerator import RandomGenerator
from fgx.utilizing.decorating.cache import cache_method


class MarginalWeightedSamplingDistribution(WeightedSamplingDistribution):
    """Weighted distribution where density is constant within marginal bins."""

    def __init__(
        self,
        samples: NDArray[np.floating],
        weights: NDArray[np.floating],
        marginal: MarginalDivision,
        individual_sample_weight: float | None = None,
    ) -> None:
        super().__init__(samples=samples, weights=weights, individual_sample_weight=individual_sample_weight)
        self._marginal = marginal

        self._binned_probabilities = np.zeros(len(self._marginal), dtype=float)
        for bin_idx, (vmin, vmax) in enumerate(self._marginal):
            in_bin = (self._unique_values >= vmin) & (self._unique_values < vmax)
            self._binned_probabilities[bin_idx] = float(np.sum(self._probabilities[in_bin]))

        total_bin_prob = float(np.sum(self._binned_probabilities))
        if total_bin_prob <= 0:
            raise ValueError("marginal bins do not cover the weighted samples")
        self._binned_probabilities /= total_bin_prob

    @cache_method
    def pdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return piecewise-constant mass by marginal bin."""
        x_arr = np.asarray(x, dtype=float)
        result = np.zeros_like(x_arr, dtype=float)

        for i, value in enumerate(x_arr):
            idx = self._marginal.get_bin_index(float(value))
            result[i] = float(self._binned_probabilities[idx])

        return result

    @cache_method
    def cdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return CDF using bin cumulative probabilities."""
        x_arr = np.asarray(x, dtype=float)
        result = np.zeros_like(x_arr, dtype=float)
        cumulative = np.cumsum(self._binned_probabilities)

        for i, value in enumerate(x_arr):
            idx = self._marginal.get_bin_index(float(value))
            left, right = self._marginal[idx]
            prev = cumulative[idx - 1] if idx > 0 else 0.0
            width = right - left
            if width <= 0:
                frac = 0.0
            else:
                frac = min(max((value - left) / width, 0.0), 1.0)
            result[i] = float(prev + frac * self._binned_probabilities[idx])

        return np.clip(result, 0.0, 1.0)

    @cache_method
    def maximum_pdf(self) -> float:
        """Return maximum bin probability density proxy."""
        return float(np.max(self._binned_probabilities))

    def random_sample(self, n: int = 1, rng: RandomGenerator | None = None) -> NDArray[np.floating]:
        """Draw random values by first sampling a bin then uniform in-bin value."""
        if n < 1:
            raise ValueError("n must be >= 1")
        generator = rng or RandomGenerator()

        bin_indices = generator.choices(
            seq=list(range(len(self._marginal))),
            weights=self._binned_probabilities.tolist(),
            k=n,
            replace=True,
        )

        sampled = np.zeros(n, dtype=float)
        for i, idx in enumerate(bin_indices):
            left, right = self._marginal[int(idx)]
            sampled[i] = float(generator.uniform(left, right, n=1)[0])

        return sampled
