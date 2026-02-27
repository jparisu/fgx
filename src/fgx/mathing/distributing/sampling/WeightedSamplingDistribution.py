"""Weighted sampling distribution base implementation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from fgx.mathing.distributing.sampling.SamplingDistribution import SamplingDistribution
from fgx.mathing.limits import close_enough
from fgx.utilizing.decorating.cache import cache_method


class WeightedSamplingDistribution(SamplingDistribution):
    """
    Shared weighted-statistics logic for sample-based distributions.

    Child classes provide shape-specific density/CDF/sampling behavior while
    this class implements weighted estimators and interval calculations.
    """

    def __init__(
        self,
        samples: NDArray[np.floating],
        weights: NDArray[np.floating],
        individual_sample_weight: float | None = None,
    ) -> None:
        """
        Build a weighted empirical distribution backbone.

        Args:
            samples (NDArray[np.floating]): Observed sample values.
            weights (NDArray[np.floating]): Non-negative sample weights with the
                same shape as ``samples``.
            individual_sample_weight (float | None): Reference weight used to
                estimate effective sample size. If ``None``, uses
                ``max(weights)``.

        Returns:
            None
        """
        sample_arr = np.asarray(samples, dtype=float)
        weight_arr = np.asarray(weights, dtype=float)

        if sample_arr.size == 0:
            raise ValueError("Samples array cannot be empty.")
        if sample_arr.shape != weight_arr.shape:
            raise ValueError("samples and weights must have the same shape")
        if np.any(weight_arr < 0):
            raise ValueError("weights must be non-negative")

        total_weight = float(np.sum(weight_arr))
        if total_weight <= 0:
            raise ValueError("sum of weights must be positive")

        self._samples = sample_arr
        self._weights = weight_arr
        self._total_weight = total_weight

        if individual_sample_weight is None:
            max_weight = float(np.max(weight_arr))
            self._individual_sample_weight = max_weight
        else:
            self._individual_sample_weight = float(individual_sample_weight)
        if self._individual_sample_weight <= 0:
            raise ValueError("individual_sample_weight must be positive")

        unique_values = np.unique(sample_arr)
        unique_values.sort()
        self._unique_values = unique_values

        probs = np.zeros_like(unique_values, dtype=float)
        for i, value in enumerate(unique_values):
            mask = close_enough(sample_arr, value)
            probs[i] = float(np.sum(weight_arr[mask]) / total_weight)
        self._probabilities = probs

        self._neff = self.effective_sample_size()

    @cache_method
    def effective_sample_size(self) -> float:
        """
        Return effective sample size estimate.

        Returns:
            float: Effective sample size ``sum(weights) / individual_sample_weight``.
        """
        return float(self._total_weight / self._individual_sample_weight)

    @cache_method
    def mean(self) -> float:
        """
        Return weighted mean.

        Returns:
            float: Weighted mean of the samples.
        """
        return float(np.sum(self._samples * self._weights) / self._total_weight)

    @cache_method
    def variance(self, ddof: int = 1) -> float:
        """
        Return weighted variance with finite-sample correction.

        Args:
            ddof (int): Delta degrees of freedom for correction.

        Returns:
            float: Corrected weighted variance estimate.
        """
        if ddof < 0:
            raise ValueError("ddof must be >= 0")
        if self._neff <= ddof:
            raise ValueError("effective sample size must be greater than ddof")

        raw = float(np.sum(self._weights * (self._samples - self.mean()) ** 2) / self._total_weight)
        correction = self._neff / (self._neff - ddof)
        return float(raw * correction)

    @cache_method
    def moded(self) -> float:
        """
        Return mode based on weighted probabilities.

        Returns:
            float: Value with highest weighted probability mass.
        """
        max_prob_idx = int(np.argmax(self._probabilities))
        return float(self._unique_values[max_prob_idx])

    @cache_method
    def median(self) -> float:
        """
        Return weighted median.

        Returns:
            float: Weighted median value.
        """
        cumulative = 0.0
        for value, prob in zip(self._unique_values, self._probabilities):
            cumulative += float(prob)
            if cumulative >= 0.5:
                return float(value)
        return float(self._unique_values[-1])

    def mean_confidence_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        """
        Return two-sided t-based confidence interval for the mean.

        Args:
            confidence_level (float): Confidence mass in ``(0, 1)``.

        Returns:
            tuple[float, float]: Lower and upper confidence bounds for the mean.
        """
        if self._neff <= 1:
            return (-np.inf, np.inf)

        std_err = self.std(ddof=1) / np.sqrt(self._neff)
        half_width = std_err * stats.t.ppf((1 + confidence_level) / 2, self._neff - 1)
        return (self.mean() - half_width, self.mean() + half_width)

    def variance_confidence_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        """
        Return two-sided chi-square confidence interval for variance.

        Args:
            confidence_level (float): Confidence mass in ``(0, 1)``.

        Returns:
            tuple[float, float]: Lower and upper confidence bounds for variance.
        """
        if self._neff <= 1:
            return (0.0, np.inf)

        alpha = 1.0 - confidence_level
        chi2_lower = stats.chi2.ppf(alpha / 2, self._neff - 1)
        chi2_upper = stats.chi2.ppf(1 - alpha / 2, self._neff - 1)
        variance = self.variance(ddof=1)
        lower = (self._neff - 1) * variance / chi2_upper
        upper = (self._neff - 1) * variance / chi2_lower
        return (float(lower), float(upper))
