"""Shared synthetic data generation helpers for toy dataset assets."""

from __future__ import annotations

import math

import numpy as np
from numpy.random import Generator

_SQRT2: float = math.sqrt(2.0)
_vec_erf = np.vectorize(math.erf)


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
    u: np.ndarray = 0.5 * (1.0 + _vec_erf(z / _SQRT2))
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
    """
    lo, hi = limits
    cov: np.ndarray = np.array([[1.0, corr], [corr, 1.0]])
    z: np.ndarray = rng.multivariate_normal([0.0, 0.0], cov, size=n)
    return _transform(z, normality, lo, hi)
