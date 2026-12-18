"""Shared helpers for empirical sampling distributions."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.mathing._shared import coerce_sample_matrix as _coerce_sample_matrix
from fgx.mathing.localiting.marginalizing._shared import Limits, assign_bin, assign_bins
from fgx.mathing.randoming import RandomGenerator, resolve_rng

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any


def coerce_sample_matrix(data: ndarray) -> np.ndarray:
    """Return empirical samples as a normalized, independent matrix copy."""
    return _coerce_sample_matrix(data, min_samples=1, copy=True)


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
    rng: RandomGenerator | int | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``n`` rows drawn with replacement from the stored sample corpus.

    Args:
        samples: ``(n_samples, d)`` sample matrix.
        n: Number of rows to draw (non-negative).
        rng: :class:`RandomGenerator`, integer seed, or ``None`` for the
            library-wide default generator.
        weights: Optional non-negative row weights (bootstrap probabilities
            proportional to them).

    Returns:
        Array of shape ``(n, d)``.

    Raises:
        TypeError: If ``rng`` is not a valid random source.
        ValueError: If ``n`` is negative.
    """
    generator = resolve_rng(rng)
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return np.empty((0, samples.shape[1]), dtype=float)

    probabilities = None if weights is None else weights / float(np.sum(weights))
    chosen = generator.numpy.choice(samples.shape[0], size=n, replace=True, p=probabilities)
    return np.asarray(samples[chosen], dtype=float)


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
        index = assign_bin(float(point[dim]), limits, mode)
        if index is None:
            return None
        indices.append(index)

    return tuple(indices)


def histogram_bins(
    samples: np.ndarray, *, bin_limits: list[np.ndarray], mode: Limits
) -> tuple[np.ndarray, np.ndarray]:
    """Return the histogram bin of every sample row (vectorized :func:`histogram_bin`).

    Args:
        samples: ``(n, d)`` sample matrix.
        bin_limits: One breakpoint array per dimension.
        mode: Out-of-range policy.

    Returns:
        A pair ``(indices, covered)``: an ``(n, d)`` integer array of bin
        indices and an ``(n,)`` boolean array that is ``False`` for the rows
        :func:`histogram_bin` maps to ``None``.
    """
    indices = np.zeros(samples.shape, dtype=np.int64)
    covered = np.ones(samples.shape[0], dtype=bool)
    for dim, limits in enumerate(bin_limits):
        dim_indices, dim_valid = assign_bins(samples[:, dim], limits, mode)
        indices[:, dim] = dim_indices
        covered &= dim_valid
    return indices, covered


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

    sample_bins, covered = histogram_bins(samples, bin_limits=bin_limits, mode=mode)
    same_bin = covered & np.all(sample_bins == np.asarray(target_bin, dtype=np.int64), axis=1)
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
