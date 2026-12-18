"""Shared synthetic data generation helpers for toy dataset assets."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.random import Generator
from scipy.special import erf

_SQRT2: float = math.sqrt(2.0)


def _default_f(x1: float, x2: float, x3: float) -> float:  # noqa: ARG001
    """Default target function: sin(x1) + x2."""
    return float(np.sin(x1) + x2)


def _resolve_norm(
    distribution: float | dict[str, float],
    feat: str,
) -> float:
    """Extract and validate the normality parameter for one feature."""
    v: float = distribution[feat] if isinstance(distribution, dict) else float(distribution)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"distribution value for '{feat}' must be in [0, 1]")
    return v


def _resolve_limits(
    x_limits: tuple[float, float] | dict[str, tuple[float, float]],
    feat: str,
) -> tuple[float, float]:
    """Extract and validate the value range for one feature."""
    raw: tuple[float, float] = x_limits[feat] if isinstance(x_limits, dict) else x_limits
    lo, hi = float(raw[0]), float(raw[1])
    if lo >= hi:
        raise ValueError(f"x_limits for '{feat}': lower bound must be < upper bound")
    return lo, hi


def _transform(z: np.ndarray, normality: float, lo: float, hi: float) -> np.ndarray:
    """Transform a standard-normal array to a blended uniform/normal within [lo, hi]."""
    u: np.ndarray = 0.5 * (1.0 + erf(z / _SQRT2))
    uniform_part: np.ndarray = lo + u * (hi - lo)
    center: float = (lo + hi) / 2.0
    scale: float = (hi - lo) / 6.0
    normal_part: np.ndarray = center + z * scale
    result: np.ndarray = (1.0 - normality) * uniform_part + normality * normal_part
    return result


def generate_2d(
    corr: float,
    normality: float,
    n: int,
    limits: tuple[float, float],
    rng: Generator,
) -> np.ndarray:
    """Return shape (n, 2) correlated samples scaled to limits.

    Uses the Gaussian copula so that correlation is preserved across distribution
    mixtures.  normality=0 produces uniform marginals; normality=1 produces normal
    marginals scaled so that ±3σ aligns with the limits.

    Args:
        corr: Copula correlation, in ``[-1, 1]``.
        normality: Normality mixture, in ``[0, 1]``.
        n: Number of samples.
        limits: Value range ``(low, high)``.
        rng: NumPy generator that supplies the draws.

    Returns:
        Float array of shape ``(n, 2)``.
    """
    lo, hi = limits
    cov: np.ndarray = np.array([[1.0, corr], [corr, 1.0]])
    z: np.ndarray = rng.multivariate_normal([0.0, 0.0], cov, size=n)
    return _transform(z, normality, lo, hi)


def generate_features(
    n: int,
    corr: float,
    distribution: float | dict[str, float],
    x_limits: tuple[float, float] | dict[str, tuple[float, float]],
    rng: Generator,
) -> dict[str, np.ndarray]:
    """Return the ``x1``, ``x2`` and ``x3`` columns of a toy dataset.

    ``x1`` and ``x2`` are drawn as a correlated pair through a Gaussian copula;
    ``x3`` is independent.

    Args:
        n: Number of samples (positive).
        corr: Copula correlation between ``x1`` and ``x2``, in ``[-1, 1]``.
        distribution: Normality mixture in ``[0, 1]``, global or per feature.
        x_limits: Value range, global or per feature.
        rng: NumPy generator that supplies every draw.

    Returns:
        Mapping from feature name to an array of ``n`` values.

    Raises:
        ValueError: If a normality value or a range is invalid.
    """
    x1_norm = _resolve_norm(distribution, "x1")
    x2_norm = _resolve_norm(distribution, "x2")
    x3_norm = _resolve_norm(distribution, "x3")
    x1_lo, x1_hi = _resolve_limits(x_limits, "x1")
    x2_lo, x2_hi = _resolve_limits(x_limits, "x2")
    x3_lo, x3_hi = _resolve_limits(x_limits, "x3")

    if isinstance(distribution, dict) or isinstance(x_limits, dict):
        cov: np.ndarray = np.array([[1.0, corr], [corr, 1.0]])
        z12: np.ndarray = rng.multivariate_normal([0.0, 0.0], cov, size=n)
        x1_vals = _transform(z12[:, 0], x1_norm, x1_lo, x1_hi)
        x2_vals = _transform(z12[:, 1], x2_norm, x2_lo, x2_hi)
    else:
        x12 = generate_2d(corr, x1_norm, n, (x1_lo, x1_hi), rng)
        x1_vals = x12[:, 0]
        x2_vals = x12[:, 1]

    x3_vals = _transform(rng.standard_normal(n), x3_norm, x3_lo, x3_hi)
    return {"x1": x1_vals, "x2": x2_vals, "x3": x3_vals}


def evaluate_signal(
    f: Callable[[float, float, float], float] | None,
    features: dict[str, np.ndarray],
) -> np.ndarray:
    """Evaluate the toy target function on every generated row.

    Args:
        f: Scalar function ``(x1, x2, x3) -> float``; ``None`` uses
            ``sin(x1) + x2``.
        features: Columns returned by :func:`generate_features`.

    Returns:
        Float array with one value per row.
    """
    target_f = f if f is not None else _default_f
    return np.array(
        [
            target_f(float(a), float(b), float(c))
            for a, b, c in zip(features["x1"], features["x2"], features["x3"], strict=True)
        ],
        dtype=float,
    )
