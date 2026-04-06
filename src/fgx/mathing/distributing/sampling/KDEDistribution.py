"""Kernel density estimation distribution."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fgx.mathing.distributing.Distribution import Distribution
from fgx.mathing.distributing.sampling.SamplingDistribution import SamplingDistribution
from fgx.mathing.locating.kernelling.Bandwidth import Bandwidth
from fgx.mathing.locating.kernelling.EpanechnikovKernel import EpanechnikovKernel
from fgx.mathing.locating.kernelling.GaussianKernel import GaussianKernel
from fgx.mathing.locating.kernelling.Kernel import Kernel
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class KDEDistribution(SamplingDistribution):
    """Represent a one-dimensional kernel density estimate."""

    def __init__(
        self,
        points: ArrayLike,
        kernel: Kernel | None = None,
        weights: ArrayLike | None = None,
    ) -> None:
        """Store validated KDE inputs and the resolved one-dimensional kernel bandwidth."""
        super().__init__(points=points, weights=weights)
        self._kernel = GaussianKernel() if kernel is None else kernel
        self._bandwidth = self._resolve_bandwidth()
        self._kernel_kind = self._resolve_kernel_kind()
        self._normal = NormalDist()

    def mean(self) -> float:
        """Return the mean of the KDE distribution."""
        return float(np.sum(self._probabilities * self._points))

    def variance(self) -> float:
        """Return the variance of the KDE distribution."""
        centered = self._points - self.mean()
        point_variance = float(np.sum(self._probabilities * np.square(centered)))
        return point_variance + (self._kernel_variance() * self._bandwidth * self._bandwidth)

    def pdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the density of the KDE distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        standardized = (value_array[:, np.newaxis] - self._points[np.newaxis, :]) / self._bandwidth
        densities = (
            np.sum(
                self._probabilities[np.newaxis, :] * self._kernel_pdf(standardized),
                axis=1,
            )
            / self._bandwidth
        )
        return Distribution.normalize_output(densities)

    def cdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the cumulative probability of the KDE distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        standardized = (value_array[:, np.newaxis] - self._points[np.newaxis, :]) / self._bandwidth
        probabilities = np.sum(
            self._probabilities[np.newaxis, :] * self._kernel_cdf(standardized),
            axis=1,
        )
        return Distribution.normalize_output(probabilities)

    def _percentiles(self, probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the percentiles of the KDE distribution."""
        result, interior_indices = self._prepare_percentile_result(probabilities, self.support())

        for index in interior_indices:
            probability = probabilities[index]
            result[index] = self._bisect_percentile(float(probability))
        return result

    def max_pdf(self) -> float:
        """Return the maximum density of the KDE distribution."""
        lower_bound, upper_bound = self._finite_search_bounds()
        grid_size = max(1025, 257 * self.sample_size)
        grid = np.linspace(lower_bound, upper_bound, grid_size, dtype=float)
        densities = np.asarray(self.pdf(grid), dtype=float)
        best_index = int(np.argmax(densities))

        interval_lower = float(grid[max(best_index - 1, 0)])
        interval_upper = float(grid[min(best_index + 1, grid.shape[0] - 1)])
        if interval_upper <= interval_lower:
            return float(densities[best_index])

        golden_ratio = (math.sqrt(5.0) - 1.0) / 2.0
        left = interval_upper - (golden_ratio * (interval_upper - interval_lower))
        right = interval_lower + (golden_ratio * (interval_upper - interval_lower))

        for _ in range(64):
            left_density = float(self.pdf(left))
            right_density = float(self.pdf(right))
            if left_density < right_density:
                interval_lower = left
                left = right
                right = interval_lower + (golden_ratio * (interval_upper - interval_lower))
            else:
                interval_upper = right
                right = left
                left = interval_upper - (golden_ratio * (interval_upper - interval_lower))

        midpoint = (interval_lower + interval_upper) / 2.0
        return float(self.pdf(midpoint))

    def sample(
        self,
        size: int = 1,
        generator: RandomGenerator | None = None,
    ) -> float | NDArray[np.float64]:
        """Return samples from the KDE distribution."""
        if size <= 0:
            raise ValueError("KDEDistribution requires a strictly positive size.")
        resolved_generator = RandomGenerator() if generator is None else generator
        sampled_indices = self._draw_indices(size=size, generator=resolved_generator)
        samples = np.array(
            [
                self._points[index] + (self._bandwidth * self._sample_standard_kernel(resolved_generator))
                for index in sampled_indices
            ],
            dtype=float,
        )
        return Distribution.normalize_output(samples)

    def support(self) -> tuple[float, float]:
        """Return the support of the KDE distribution."""
        if self._kernel_kind == "gaussian":
            return -math.inf, math.inf
        lower = float(np.min(self._points) - self._bandwidth)
        upper = float(np.max(self._points) + self._bandwidth)
        return lower, upper

    def _resolve_bandwidth(self) -> float:
        """Return the scalar bandwidth used by the one-dimensional KDE."""
        bandwidth = self._kernel.bandwidth
        if bandwidth is None:
            bandwidth = Bandwidth.silverman(values=self._points)
        bandwidth_value = bandwidth.value
        if bandwidth_value.ndim == 0:
            scalar_bandwidth = float(bandwidth_value)
        elif bandwidth_value.ndim == 1 and bandwidth_value.shape[0] == 1:
            scalar_bandwidth = float(bandwidth_value[0])
        else:
            raise ValueError("KDEDistribution currently supports scalar one-dimensional bandwidths only.")
        if scalar_bandwidth <= 0.0:
            raise ValueError("KDEDistribution requires a strictly positive bandwidth.")
        return scalar_bandwidth

    def _resolve_kernel_kind(self) -> str:
        """Return the normalized kernel family name used by the KDE."""
        if isinstance(self._kernel, GaussianKernel):
            return "gaussian"
        if isinstance(self._kernel, EpanechnikovKernel):
            return "epanechnikov"
        raise ValueError("KDEDistribution currently supports GaussianKernel and EpanechnikovKernel only.")

    def _kernel_pdf(self, standardized: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return normalized kernel densities for standardized distances."""
        if self._kernel_kind == "gaussian":
            return np.exp(-0.5 * np.square(standardized)) / math.sqrt(2.0 * math.pi)
        return 0.75 * np.clip(1.0 - np.square(standardized), a_min=0.0, a_max=None)

    def _kernel_cdf(self, standardized: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return normalized kernel cumulative probabilities for standardized distances."""
        if self._kernel_kind == "gaussian":
            flattened = standardized.reshape(-1)
            values = np.array([self._normal.cdf(float(value)) for value in flattened], dtype=float)
            return values.reshape(standardized.shape)

        probabilities = np.zeros_like(standardized, dtype=float)
        lower_mask = standardized <= -1.0
        upper_mask = standardized >= 1.0
        middle_mask = (~lower_mask) & (~upper_mask)
        probabilities[upper_mask] = 1.0
        middle_values = standardized[middle_mask]
        probabilities[middle_mask] = 0.5 + (0.75 * middle_values) - (0.25 * np.power(middle_values, 3.0))
        return probabilities

    def _kernel_variance(self) -> float:
        """Return the variance of the standardized normalized kernel."""
        return 1.0 if self._kernel_kind == "gaussian" else 0.2

    def _sample_standard_kernel(self, generator: RandomGenerator) -> float:
        """Return one random draw from the standardized normalized kernel."""
        if self._kernel_kind == "gaussian":
            return generator.gaussian(mu=0.0, sigma=1.0)

        while True:
            candidate = generator.uniform(-1.0, 1.0)
            if generator.random() <= 1.0 - (candidate * candidate):
                return candidate

    def _finite_search_bounds(self) -> tuple[float, float]:
        """Return finite bounds used by percentile inversion and density maximization."""
        if self._kernel_kind == "gaussian":
            margin = max(8.0 * self._bandwidth, 1.0)
            return float(np.min(self._points) - margin), float(np.max(self._points) + margin)
        support_lower, support_upper = self.support()
        return support_lower, support_upper

    def _bisect_percentile(self, probability: float) -> float:
        """Return one percentile using bounded bisection on the KDE CDF."""
        lower_bound, upper_bound = self._finite_search_bounds()
        width = max(upper_bound - lower_bound, self._bandwidth)

        while float(self.cdf(lower_bound)) > probability:
            lower_bound -= width
            width *= 2.0

        width = max(upper_bound - lower_bound, self._bandwidth)
        while float(self.cdf(upper_bound)) < probability:
            upper_bound += width
            width *= 2.0

        for _ in range(96):
            midpoint = (lower_bound + upper_bound) / 2.0
            if float(self.cdf(midpoint)) < probability:
                lower_bound = midpoint
            else:
                upper_bound = midpoint

        return (lower_bound + upper_bound) / 2.0
