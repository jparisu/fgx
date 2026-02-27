"""Shared helpers for toy and external dataset resources."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def ensure_rng(rng: RandomGenerator | None) -> RandomGenerator:
    """Return a random generator, creating a seeded default when missing."""
    return rng if rng is not None else RandomGenerator(seed=42)


def validate_limits(limits: Sequence[float], name: str) -> tuple[float, float]:
    """Validate finite ascending numeric limits.

    Args:
        limits: Two-item sequence ``[low, high]``.
        name: Parameter name used in error messages.

    Returns:
        Tuple ``(low, high)``.

    Raises:
        ValueError: If limits are malformed or invalid.
    """
    if len(limits) != 2:
        raise ValueError(f"{name} must contain exactly two values: [low, high].")

    low, high = float(limits[0]), float(limits[1])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError(f"{name} must satisfy finite high > low. Got {list(limits)}.")
    return low, high


def validate_use_columns(
    columns: Sequence[str] | None,
    default_columns: Sequence[str],
    required_target: str,
) -> list[str]:
    """Resolve and validate selected dataset columns.

    Args:
        columns: User-selected columns or ``None`` for default columns.
        default_columns: Module default column list.
        required_target: Target column that must be included.

    Returns:
        Validated column list.

    Raises:
        ValueError: If the target column is missing.
    """
    resolved = list(default_columns if columns is None else columns)
    if required_target not in resolved:
        raise ValueError(f"Selected columns must include target column '{required_target}'.")
    return resolved


def sample_1d(
    n: int,
    limits: tuple[float, float],
    uniformity: float,
    rng: RandomGenerator,
    z: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """Generate one-dimensional samples with controllable spread.

    Args:
        n: Number of samples.
        limits: Value range ``(low, high)``.
        uniformity: In ``[0, 1]`` where ``0`` is deterministic center and ``1``
            is uniform random.
        rng: Random generator.
        z: Optional latent normal values for correlated generation.

    Returns:
        One-dimensional sample array.

    Raises:
        ValueError: If ``uniformity`` is outside ``[0, 1]``.
    """
    if not 0.0 <= uniformity <= 1.0:
        raise ValueError(f"uniformity must be in [0,1]. Got {uniformity}.")

    low, high = limits
    center = 0.5 * (low + high)
    span = high - low

    if uniformity == 0.0:
        return np.full(n, center, dtype=float)

    if uniformity == 1.0:
        return np.asarray(rng.uniform(low, high, n=n), dtype=float)

    latent = np.asarray(rng.gauss(n=n), dtype=float) if z is None else np.asarray(z, dtype=float)

    # Use a monotonic standard deviation schedule from concentrated to diffuse.
    base_std = span / 6.0
    std_multiplier = uniformity / max(1e-12, 1.0 - uniformity)
    samples = center + base_std * std_multiplier * latent
    samples = np.clip(samples, low, high)

    min_value = float(np.min(samples))
    max_value = float(np.max(samples))
    if max_value == min_value:
        return np.full(n, center, dtype=float)

    normalized = (samples - min_value) / (max_value - min_value)
    return (low + normalized * (high - low)).astype(float)


def rescale_to_limits(values: NDArray[np.floating], limits: tuple[float, float]) -> NDArray[np.floating]:
    """Rescale values linearly to requested limits."""
    low, high = limits
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    if max_value == min_value:
        return np.full_like(values, 0.5 * (low + high), dtype=float)
    normalized = (values - min_value) / (max_value - min_value)
    return (low + normalized * (high - low)).astype(float)


def normal_cdf(values: NDArray[np.floating]) -> NDArray[np.floating]:
    """Vectorized standard normal cumulative distribution."""
    erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf(values / math.sqrt(2.0)))


ToyTargetFunction = Callable[[NDArray[np.floating], NDArray[np.floating]], NDArray[np.floating]]
