"""Shared helpers for toy and external dataset resources."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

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

    def _rank_uniform(values: NDArray[np.floating]) -> NDArray[np.floating]:
        arr = np.asarray(values, dtype=float).reshape(-1)
        if arr.size == 1:
            return np.asarray([0.5], dtype=float)
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(arr.size, dtype=float)
        ranks[order] = np.arange(arr.size, dtype=float)
        return (ranks + 0.5) / float(arr.size)

    latent = np.asarray(rng.gauss(n=n), dtype=float) if z is None else np.asarray(z, dtype=float)
    latent = latent.reshape(-1)
    if latent.size != n:
        raise ValueError(f"Latent input size must match n={n}. Got latent size {latent.size}.")

    if np.allclose(latent, latent[0]):
        return np.full(n, center, dtype=float)

    if uniformity == 1.0:
        if z is None:
            return np.asarray(rng.uniform(low, high, n=n), dtype=float)
        return (low + _rank_uniform(latent) * span).astype(float)

    # Use truncated-normal quantiles without clipping: smaller uniformity means
    # tighter concentration, and values remain bounded by limits.
    base_std = span / 6.0
    spread_multiplier = uniformity / max(1e-6, 1.0 - uniformity)
    spread_multiplier = min(spread_multiplier, 50.0)
    sigma = float(max(base_std * spread_multiplier, float(np.finfo(float).eps)))

    lower_z = (low - center) / sigma
    upper_z = (high - center) / sigma
    cdf_low = float(norm.cdf(lower_z))
    cdf_high = float(norm.cdf(upper_z))
    if np.isclose(cdf_high, cdf_low):
        return np.full(n, center, dtype=float)

    quantiles = cdf_low + _rank_uniform(latent) * (cdf_high - cdf_low)
    eps = float(np.finfo(float).eps)
    quantiles = np.clip(quantiles, eps, 1.0 - eps)
    return (center + sigma * np.asarray(norm.ppf(quantiles), dtype=float)).astype(float)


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


ToyTargetFunction2 = Callable[[NDArray[np.floating], NDArray[np.floating]], NDArray[np.floating]]
ToyTargetFunction3 = Callable[
    [NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]],
    NDArray[np.floating],
]
ToyTargetFunction = Callable[..., NDArray[np.floating]]


def call_toy_target_function(
    target_function: ToyTargetFunction,
    x1: NDArray[np.floating],
    x2: NDArray[np.floating],
    x3: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Call a toy target function supporting both 2-arg and 3-arg signatures."""
    try:
        signature = inspect.signature(target_function)
    except (TypeError, ValueError):
        signature = None

    if signature is not None:
        parameters = list(signature.parameters.values())
        has_varargs = any(parameter.kind == inspect.Parameter.VAR_POSITIONAL for parameter in parameters)
        positional = [
            parameter
            for parameter in parameters
            if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if has_varargs or len(positional) >= 3:
            return np.asarray(target_function(x1, x2, x3), dtype=float)
        if len(positional) == 2:
            return np.asarray(target_function(x1, x2), dtype=float)

    try:
        return np.asarray(target_function(x1, x2, x3), dtype=float)
    except TypeError:
        return np.asarray(target_function(x1, x2), dtype=float)
