"""Shared interface for statistical distributions."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fgx.mathing.randoming.RandomGenerator import RandomGenerator


class Distribution(ABC):
    """Define the shared interface for one-dimensional statistical distributions."""

    @abstractmethod
    def mean(self) -> float:
        """Return the distribution mean."""

    @abstractmethod
    def variance(self) -> float:
        """Return the distribution variance."""

    def std(self) -> float:
        """Return the distribution standard deviation."""
        return math.sqrt(max(self.variance(), 0.0))

    @abstractmethod
    def pdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the probability density at the provided value or values."""

    @abstractmethod
    def cdf(self, values: float | ArrayLike) -> float | NDArray[np.float64]:
        """Return the cumulative distribution at the provided value or values."""

    def percentile(self, probability: float) -> float:
        """Return the scalar percentile associated with one probability."""
        probabilities = self._coerce_probabilities(probability)
        return float(self._percentiles(probabilities)[0])

    def percentiles(self, probabilities: ArrayLike) -> NDArray[np.float64]:
        """Return the percentiles associated with the provided probabilities."""
        return self._percentiles(self._coerce_probabilities(probabilities))

    @abstractmethod
    def _percentiles(self, probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the percentiles associated with validated probabilities."""

    @abstractmethod
    def max_pdf(self) -> float:
        """Return the maximum probability density value."""

    @abstractmethod
    def sample(
        self,
        size: int = 1,
        generator: RandomGenerator | None = None,
    ) -> float | NDArray[np.float64]:
        """Return one or more random samples from the distribution."""

    @abstractmethod
    def support(self) -> tuple[float, float]:
        """Return the lower and upper bounds of the distribution support."""

    def confidence_interval_mean(
        self,
        confidence: float = 0.95,
        sample_size: int | None = None,
    ) -> tuple[float, float]:
        """Return a normal-approximation confidence interval for the mean."""
        resolved_sample_size = self._resolve_sample_size(sample_size)
        critical_value = self._critical_value(confidence)
        margin = critical_value * self.std() / math.sqrt(resolved_sample_size)
        mean_value = self.mean()
        return mean_value - margin, mean_value + margin

    def confidence_interval_std(
        self,
        confidence: float = 0.95,
        sample_size: int | None = None,
    ) -> tuple[float, float]:
        """Return a normal-approximation confidence interval for the standard deviation."""
        resolved_sample_size = self._resolve_sample_size(sample_size)
        if resolved_sample_size <= 1.0:
            raise ValueError("confidence_interval_std requires a sample size greater than one.")
        critical_value = self._critical_value(confidence)
        std_value = self.std()
        margin = critical_value * std_value / math.sqrt(2.0 * (resolved_sample_size - 1.0))
        return max(std_value - margin, 0.0), std_value + margin

    @staticmethod
    def _coerce_probabilities(probabilities: float | ArrayLike) -> NDArray[np.float64]:
        """Validate percentile probabilities and return them as a one-dimensional array."""
        probability_array = np.atleast_1d(np.asarray(probabilities, dtype=float))
        if probability_array.ndim != 1:
            raise ValueError("Percentile probabilities must be scalar or one-dimensional.")
        if np.any((probability_array < 0.0) | (probability_array > 1.0)):
            raise ValueError("Percentile probabilities must lie in the closed interval [0.0, 1.0].")
        return probability_array

    @staticmethod
    def normalize_output(values: NDArray[np.float64]) -> float | NDArray[np.float64]:
        """Return scalar outputs as floats and array outputs unchanged."""
        if values.ndim == 0:
            return float(values)
        return float(values[0]) if values.shape == (1,) else values

    @staticmethod
    def _critical_value(confidence: float) -> float:
        """Return the central normal critical value for the requested confidence."""
        if not 0.0 < confidence < 1.0:
            raise ValueError("Confidence levels must lie strictly between 0.0 and 1.0.")
        return NormalDist().inv_cdf(0.5 + (confidence / 2.0))

    @staticmethod
    def _prepare_percentile_result(
        probabilities: NDArray[np.float64],
        support: tuple[float, float],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Return boundary-filled percentile results and the interior indices to solve."""
        support_lower, support_upper = support
        result = np.where(
            probabilities <= 0.0,
            support_lower,
            np.where(probabilities >= 1.0, support_upper, np.nan),
        )
        interior_indices = np.flatnonzero((probabilities > 0.0) & (probabilities < 1.0))
        return result, interior_indices

    @abstractmethod
    def _resolve_sample_size(self, sample_size: int | None) -> float:
        """Return the effective sample size used for confidence intervals."""
