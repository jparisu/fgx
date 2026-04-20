"""Shared helpers for empirical sampling distributions."""

from __future__ import annotations

from collections.abc import Callable
from math import floor
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing.localiting.marginalizing._shared import Limits
from fgx.mathing.randoming import RandomGenerator

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


def coerce_sample_matrix(data: ndarray) -> np.ndarray:
    """Return empirical samples as a normalized matrix."""
    samples = np.asarray(data, dtype=float)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    elif samples.ndim != 2:
        raise ValueError("samples must be one-dimensional or two-dimensional")
    if samples.shape[0] == 0:
        raise ValueError("samples must contain at least one row")
    if not np.all(np.isfinite(samples)):
        raise ValueError("samples must contain only finite values")

    return samples.copy()


def coerce_weights(weights: ndarray, *, n_samples: int) -> np.ndarray:
    """Return validated sample weights."""
    normalized = np.asarray(weights, dtype=float)
    if normalized.ndim != 1:
        raise ValueError("weights must be one-dimensional")
    if normalized.size != n_samples:
        raise ValueError("weights must align with the sample rows")
    if not np.all(np.isfinite(normalized)):
        raise ValueError("weights must contain only finite values")
    if np.any(normalized < 0.0):
        raise ValueError("weights must be non-negative")
    if np.all(normalized == 0.0):
        raise ValueError("weights must contain at least one positive value")

    return normalized.copy()


def coerce_point(point: ndarray, *, dimension: int) -> np.ndarray:
    """Return a validated evaluation point."""
    normalized = np.asarray(point, dtype=float)
    if normalized.ndim == 0:
        normalized = normalized.reshape(1)
    else:
        normalized = normalized.reshape(-1)
    if normalized.size != dimension:
        raise ValueError("point must match the sample dimension")
    if not np.all(np.isfinite(normalized)):
        raise ValueError("point must contain only finite values")

    return normalized


def statistic_mean(samples: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Return the per-dimension empirical mean."""
    if weights is None:
        return np.asarray(np.mean(samples, axis=0), dtype=float)
    return np.asarray(np.average(samples, axis=0, weights=weights), dtype=float)


def statistic_variance(samples: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Return the per-dimension empirical variance."""
    mean = statistic_mean(samples, weights=weights)
    centered = samples - mean
    squared = centered**2
    if weights is None:
        return np.asarray(np.mean(squared, axis=0), dtype=float)
    return np.asarray(np.average(squared, axis=0, weights=weights), dtype=float)


def statistic_percentiles(
    samples: np.ndarray,
    probabilities: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return per-dimension empirical percentiles."""
    if weights is None:
        result = np.quantile(samples, probabilities, axis=0)
    else:
        result = np.vstack(
            [
                _weighted_quantiles_for_column(samples[:, dim], weights, probabilities)
                for dim in range(samples.shape[1])
            ]
        ).T
    if samples.shape[1] == 1:
        return np.asarray(result, dtype=float).reshape(-1)

    return np.asarray(result, dtype=float)


def statistic_median(samples: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Return the per-dimension empirical median."""
    median = statistic_percentiles(samples, np.array([0.5], dtype=float), weights=weights)
    return np.asarray(median, dtype=float).reshape(-1).copy()


def empirical_cdf(
    samples: np.ndarray, point: np.ndarray, weights: np.ndarray | None = None
) -> float:
    """Return the empirical CDF at ``point``."""
    dominated = np.all(samples <= point, axis=1)
    if weights is None:
        return float(np.mean(dominated))

    normalized = weights / float(np.sum(weights))
    return float(np.sum(normalized[dominated]))


def resample_rows(
    samples: np.ndarray,
    n: int,
    rng: RandomGenerator,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``n`` resampled rows from the stored sample corpus."""
    if not isinstance(rng, RandomGenerator):
        raise TypeError("rng must be a RandomGenerator instance")
    if n < 0:
        raise ValueError("n must be non-negative")

    indices = list(range(samples.shape[0]))
    chosen = rng.choice(
        indices, values=n, weights=None if weights is None else list(weights), replace=True
    )
    if n == 0:
        return np.empty((0, samples.shape[1]), dtype=float)

    return np.asarray(samples[np.asarray(chosen, dtype=int)], dtype=float)


def mode_from_pdf(
    samples: np.ndarray,
    pdf_fn: Callable[[np.ndarray], float],
) -> np.ndarray:
    """Return the stored sample row with the largest estimated density."""
    values = np.array([pdf_fn(sample) for sample in samples], dtype=float)
    return np.asarray(samples[int(np.argmax(values))], dtype=float).copy()


def histogram_bin(
    point: np.ndarray, *, bin_limits: list[np.ndarray], mode: Limits
) -> tuple[int, ...] | None:
    """Return the histogram bin index for a point."""
    indices: list[int] = []
    for dim, limits in enumerate(bin_limits):
        index = _assign_bin(float(point[dim]), limits, mode)
        if index is None:
            return None
        indices.append(index)

    return tuple(indices)


def histogram_volume(bin_index: tuple[int, ...], *, bin_limits: list[np.ndarray]) -> float:
    """Return the hypervolume of a histogram bin."""
    volume = 1.0
    for dim, index in enumerate(bin_index):
        volume *= _bin_width(bin_limits[dim], index)

    return float(volume)


def histogram_pdf(
    *,
    samples: np.ndarray,
    point: np.ndarray,
    bin_limits: list[np.ndarray],
    mode: Limits,
    weights: np.ndarray | None = None,
) -> float:
    """Return the histogram density at ``point``."""
    target_bin = histogram_bin(point, bin_limits=bin_limits, mode=mode)
    if target_bin is None:
        return 0.0

    sample_bins = [histogram_bin(sample, bin_limits=bin_limits, mode=mode) for sample in samples]
    same_bin = np.asarray([sample_bin == target_bin for sample_bin in sample_bins], dtype=bool)
    if weights is None:
        mass = float(np.count_nonzero(same_bin)) / samples.shape[0]
    else:
        total_weight = float(np.sum(weights))
        mass = float(np.sum(weights[same_bin])) / total_weight

    volume = float(histogram_volume(target_bin, bin_limits=bin_limits))
    return float(mass / volume)


def max_weight(weights: np.ndarray) -> float:
    """Return the maximum configured weight."""
    return float(np.asarray(np.max(weights), dtype=float))


def _weighted_quantiles_for_column(
    values: np.ndarray,
    weights: np.ndarray,
    probabilities: np.ndarray,
) -> np.ndarray:
    """Return weighted empirical quantiles for one feature column."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights) / float(np.sum(sorted_weights))
    result = []
    for probability in probabilities:
        index = int(np.searchsorted(cumulative, probability, side="left"))
        index = min(index, sorted_values.size - 1)
        result.append(float(sorted_values[index]))

    return np.asarray(result, dtype=float)


def _assign_bin(value: float, limits: np.ndarray, mode: Limits) -> int | None:
    """Return the bin index for ``value`` under the selected boundary mode."""
    lower = float(limits[0])
    upper = float(limits[-1])
    n_bins = limits.size - 1

    if mode == Limits.ZERO and (value < lower or value > upper):
        return None

    if mode == Limits.LAST:
        clamped = min(max(value, lower), upper)
        return _assign_in_range(clamped, limits)

    if mode == Limits.EXTENDED:
        if lower <= value <= upper:
            return _assign_in_range(value, limits)
        if value < lower:
            left_width = float(limits[1] - limits[0])
            if left_width <= 0.0:
                return -1
            return int(floor((value - lower) / left_width))

        right_width = float(limits[-1] - limits[-2])
        if right_width <= 0.0:
            return n_bins
        return n_bins + int(floor((value - upper) / right_width))

    return _assign_in_range(value, limits)


def _assign_in_range(value: float, limits: np.ndarray) -> int:
    """Return the in-range bin index for a value within ``limits``."""
    n_bins = limits.size - 1
    index = int(np.searchsorted(limits, value, side="right") - 1)
    if index < 0:
        return 0
    if index >= n_bins:
        return n_bins - 1

    return index


def _bin_width(limits: np.ndarray, index: int) -> float:
    """Return the width of a histogram bin, including extended bins."""
    n_bins = limits.size - 1
    if 0 <= index < n_bins:
        width = float(limits[index + 1] - limits[index])
    elif index < 0:
        width = float(limits[1] - limits[0])
    else:
        width = float(limits[-1] - limits[-2])
    if width <= 0.0:
        raise ValueError("histogram bins must have positive widths")

    return width
