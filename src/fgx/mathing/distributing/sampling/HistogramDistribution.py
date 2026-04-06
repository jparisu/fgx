"""Histogram-based sampling distribution."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fgx.mathing.distributing.Distribution import Distribution
from fgx.mathing.distributing.sampling.SamplingDistribution import SamplingDistribution
from fgx.mathing.locating.margining.MarginalLocality import MarginalLocality
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class HistogramDistribution(SamplingDistribution):
    """Represent a one-dimensional histogram distribution built from bins."""

    def __init__(
        self,
        points: ArrayLike,
        locality: MarginalLocality,
        weights: ArrayLike | None = None,
    ) -> None:
        """Store validated histogram inputs and derived bin masses."""
        super().__init__(points=points, weights=weights)
        if locality.dimension != 1:
            raise ValueError(
                "HistogramDistribution currently supports one-dimensional MarginalLocality instances only."
            )
        self._locality = locality
        self._edges = locality.edges[0]
        locations = np.asarray(locality.locate(self._points[:, np.newaxis]), dtype=int).reshape(-1)
        if np.any(locations < 0):
            raise ValueError("HistogramDistribution points must lie inside the provided locality range.")
        self._bin_widths = np.diff(self._edges)
        self._bin_weights = np.zeros(self._bin_widths.shape[0], dtype=float)
        np.add.at(self._bin_weights, locations, self._weights)
        self._bin_probabilities = self._bin_weights / float(np.sum(self._bin_weights))
        self._cdf_breaks = np.cumsum(self._bin_probabilities)
        self._positive_bins = np.flatnonzero(self._bin_probabilities > 0.0)

    def mean(self) -> float:
        """Return the mean of the histogram distribution."""
        bin_midpoints = (self._edges[:-1] + self._edges[1:]) / 2.0
        return float(np.sum(self._bin_probabilities * bin_midpoints))

    def variance(self) -> float:
        """Return the variance of the histogram distribution."""
        bin_midpoints = (self._edges[:-1] + self._edges[1:]) / 2.0
        uniform_variances = np.square(self._bin_widths) / 12.0
        second_moment = np.sum(self._bin_probabilities * (uniform_variances + np.square(bin_midpoints)))
        mean_value = self.mean()
        return float(max(second_moment - (mean_value * mean_value), 0.0))

    def pdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the density of the histogram distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        bin_indices = self._value_bin_indices(value_array)
        densities = np.zeros(value_array.shape, dtype=float)
        valid_mask = bin_indices >= 0
        densities[valid_mask] = (
            self._bin_probabilities[bin_indices[valid_mask]] / self._bin_widths[bin_indices[valid_mask]]
        )
        return Distribution.normalize_output(densities)

    def cdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the cumulative probability of the histogram distribution."""
        value_array = np.atleast_1d(np.asarray(values, dtype=float))
        probabilities = np.zeros(value_array.shape, dtype=float)
        above_mask = value_array >= self._edges[-1]
        probabilities[above_mask] = 1.0

        inside_mask = (value_array >= self._edges[0]) & (value_array < self._edges[-1])
        if np.any(inside_mask):
            inside_values = value_array[inside_mask]
            bin_indices = self._value_bin_indices(inside_values)
            previous_mass = np.where(bin_indices == 0, 0.0, self._cdf_breaks[bin_indices - 1])
            left_edges = self._edges[bin_indices]
            within_fraction = (inside_values - left_edges) / self._bin_widths[bin_indices]
            probabilities[inside_mask] = previous_mass + (self._bin_probabilities[bin_indices] * within_fraction)

        return Distribution.normalize_output(probabilities)

    def _percentiles(self, probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the percentiles of the histogram distribution."""
        result, interior_indices = self._prepare_percentile_result(probabilities, self.support())

        for index in interior_indices:
            probability = probabilities[index]
            bin_index = int(np.searchsorted(self._cdf_breaks, probability, side="left"))
            previous_mass = 0.0 if bin_index == 0 else float(self._cdf_breaks[bin_index - 1])
            bin_mass = float(self._bin_probabilities[bin_index])
            if bin_mass == 0.0:
                result[index] = self._edges[bin_index]
                continue
            fraction = (float(probability) - previous_mass) / bin_mass
            result[index] = self._edges[bin_index] + (fraction * self._bin_widths[bin_index])
        return result

    def max_pdf(self) -> float:
        """Return the maximum density of the histogram distribution."""
        densities = self._bin_probabilities / self._bin_widths
        return float(np.max(densities))

    def sample(
        self,
        size: int = 1,
        generator: RandomGenerator | None = None,
    ) -> float | NDArray[np.float64]:
        """Return samples from the histogram distribution."""
        if size <= 0:
            raise ValueError("HistogramDistribution requires a strictly positive size.")
        resolved_generator = RandomGenerator() if generator is None else generator
        bin_indices = resolved_generator.choices(
            list(range(self._bin_probabilities.shape[0])),
            weights=self._bin_probabilities.tolist(),
            k=size,
        )
        samples = np.array(
            [
                resolved_generator.uniform(self._edges[bin_index], self._edges[bin_index + 1])
                for bin_index in bin_indices
            ],
            dtype=float,
        )
        return Distribution.normalize_output(samples)

    def support(self) -> tuple[float, float]:
        """Return the support of the histogram distribution."""
        first_positive = int(self._positive_bins[0])
        last_positive = int(self._positive_bins[-1])
        return float(self._edges[first_positive]), float(self._edges[last_positive + 1])

    def _value_bin_indices(self, values: NDArray[np.float64]) -> NDArray[np.int64]:
        """Return the histogram bin index for each value or `-1` outside the edges."""
        indices = np.searchsorted(self._edges, values, side="right") - 1
        indices = np.where(values == self._edges[-1], self._bin_widths.shape[0] - 1, indices)
        outside_mask = (values < self._edges[0]) | (values > self._edges[-1])
        return np.where(outside_mask, -1, indices).astype(np.int64)
