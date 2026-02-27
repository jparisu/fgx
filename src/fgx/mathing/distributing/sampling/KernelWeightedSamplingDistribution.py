"""Kernel-smoothed weighted sampling distribution."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from fgx.mathing.distributing.sampling.WeightedSamplingDistribution import WeightedSamplingDistribution
from fgx.mathing.kerneling.Kernel import Kernel
from fgx.mathing.randoming.RandomGenerator import RandomGenerator
from fgx.utilizing.decorating.cache import cache_method


class KernelWeightedSamplingDistribution(WeightedSamplingDistribution):
    """Weighted distribution smoothed by a kernel centered at each sample."""

    def __init__(
        self,
        samples: NDArray[np.floating],
        weights: NDArray[np.floating],
        kernel: Kernel,
        individual_sample_weight: float | None = None,
    ) -> None:
        super().__init__(samples=samples, weights=weights, individual_sample_weight=individual_sample_weight)
        if kernel.bandwidth() is None:
            raise ValueError("kernel must have a bandwidth configured")
        self._kernel = kernel

    @cache_method
    def pdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Evaluate kernel-smoothed PDF."""
        x_arr = np.asarray(x, dtype=float)
        result = np.zeros_like(x_arr, dtype=float)
        normalized_weights = self._weights / self._total_weight

        for i, value in enumerate(x_arr):
            point = np.asarray([value], dtype=float)
            accum = 0.0
            for sample, weight in zip(self._samples, normalized_weights):
                accum += float(weight) * float(self._kernel.apply(point, np.asarray([sample], dtype=float)))
            result[i] = accum
        return result

    @cache_method
    def cdf(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Numerically integrate PDF on sorted support induced by ``x``."""
        x_arr = np.asarray(x, dtype=float)
        if x_arr.size == 0:
            return np.asarray([], dtype=float)

        order = np.argsort(x_arr)
        x_sorted = x_arr[order]
        pdf_sorted = self.pdf(x_sorted)

        cdf_sorted = np.zeros_like(x_sorted, dtype=float)
        for i in range(1, len(x_sorted)):
            dx = x_sorted[i] - x_sorted[i - 1]
            cdf_sorted[i] = cdf_sorted[i - 1] + 0.5 * (pdf_sorted[i] + pdf_sorted[i - 1]) * dx

        if cdf_sorted[-1] > 0:
            cdf_sorted /= cdf_sorted[-1]

        cdf = np.zeros_like(cdf_sorted)
        cdf[order] = cdf_sorted
        return np.clip(cdf, 0.0, 1.0)

    @cache_method
    def maximum_pdf(self) -> float:
        """Return maximum estimated PDF value at observed samples."""
        return float(np.max(self.pdf(self._samples)))

    def random_sample(
        self, n: int = 1, rng: RandomGenerator | None = None, samples_per_pdf: int = 200
    ) -> NDArray[np.floating]:
        """Draw approximate samples from a discretized PDF."""
        if n < 1:
            raise ValueError("n must be >= 1")
        if samples_per_pdf < 2:
            raise ValueError("samples_per_pdf must be >= 2")

        generator = rng or RandomGenerator()
        bw = self._kernel.bandwidth()
        assert bw is not None

        extension = float(np.sqrt(bw.matrix()[0, 0]) * 8.0)
        if extension <= 0:
            extension = 1.0

        grid = np.linspace(np.min(self._samples) - extension, np.max(self._samples) + extension, num=samples_per_pdf)
        pdf_values = self.pdf(grid)

        sampled_idx = generator.from_pdf(pdf_values.tolist(), n=n)
        return grid[np.asarray(sampled_idx, dtype=int)]
