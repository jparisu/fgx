"""Toy regression dataset generators."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from fgx.mathing.randoming.RandomGenerator import RandomGenerator
from fgx.resourcing.dataseting._shared import (
    ToyTargetFunction,
    call_toy_target_function,
    ensure_rng,
    rescale_to_limits,
    sample_1d,
    validate_limits,
)


def toy_regression_dataset(
    n_samples: int = 500,
    x1_limits: Sequence[float] = (-math.pi, math.pi),
    x2_limits: Sequence[float] | None = (-math.pi, math.pi),
    y_limits: Sequence[float] | None = None,
    rng: RandomGenerator | None = None,
    uniformity_x1: float = 1.0,
    uniformity_x2: float = 1.0,
    correlation: float = 0.0,
    x3_balance: float = 0.5,
    x3_correlation: float = 0.0,
    target_function: ToyTargetFunction = lambda x1, x2, x3: np.sin(x1) + x2 + np.where(x3 > 0.5, 1.0, -1.0),
) -> tuple[pd.DataFrame, pd.Series]:
    """Create a synthetic regression dataset with ``x1``, ``x2``, and binary ``x3``.

    Args:
        n_samples: Number of generated samples.
        x1_limits: Value limits for ``x1``.
        x2_limits: Value limits for ``x2``. If ``None``, uses ``x1_limits``.
        y_limits: Optional value limits for target rescaling.
        rng: Random generator. If ``None``, a deterministic default is used.
        uniformity_x1: Marginal spread control for ``x1`` in ``[0, 1]``.
        uniformity_x2: Marginal spread control for ``x2`` in ``[0, 1]``.
        correlation: Approximate latent correlation between ``x1`` and ``x2``
            in ``[-1, 1]``.
        x3_balance: Probability of ``x3=1`` in ``[0, 1]``.
        x3_correlation: Approximate latent correlation strength in ``[-1, 1]``
            between ``x3`` and ``x1``.
        target_function: Callable used to compute the regression target. It can
            accept either ``(x1, x2)`` or ``(x1, x2, x3)``.

    Returns:
        ``(X, y)`` where ``X`` has columns ``x1``, ``x2``, and ``x3`` and
        ``y`` is a named series ``y``.

    Raises:
        ValueError: If argument constraints are not satisfied.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be > 0. Got {n_samples}.")

    if x2_limits is None:
        x2_limits = x1_limits

    if not -1.0 <= correlation <= 1.0:
        raise ValueError(f"correlation must be in [-1,1]. Got {correlation}.")
    if not 0.0 <= x3_balance <= 1.0:
        raise ValueError(f"x3_balance must be in [0,1]. Got {x3_balance}.")
    if not -1.0 <= x3_correlation <= 1.0:
        raise ValueError(f"x3_correlation must be in [-1,1]. Got {x3_correlation}.")

    x1_lims = validate_limits(x1_limits, "x1_limits")
    x2_lims = validate_limits(x2_limits, "x2_limits")
    y_lims = validate_limits(y_limits, "y_limits") if y_limits is not None else None

    local_rng = ensure_rng(rng)

    x1 = sample_1d(n_samples, x1_lims, uniformity_x1, local_rng)

    x1_std = float(np.std(x1, ddof=0))
    z1 = np.zeros(n_samples, dtype=float) if x1_std == 0.0 else (x1 - float(np.mean(x1))) / x1_std
    eps = np.asarray(local_rng.gauss(n=n_samples), dtype=float)
    z2 = correlation * z1 + math.sqrt(max(0.0, 1.0 - correlation**2)) * eps
    x2 = sample_1d(n_samples, x2_lims, uniformity_x2, local_rng, z=z2)

    if x3_balance == 0.0:
        x3 = np.zeros(n_samples, dtype=int)
    elif x3_balance == 1.0:
        x3 = np.ones(n_samples, dtype=int)
    else:
        eps3 = np.asarray(local_rng.gauss(n=n_samples), dtype=float)
        x3_ref = z1
        z3 = x3_correlation * x3_ref + math.sqrt(max(0.0, 1.0 - x3_correlation**2)) * eps3
        threshold = float(np.quantile(z3, 1.0 - x3_balance))
        x3 = (z3 > threshold).astype(int)

    y_values = call_toy_target_function(target_function, x1, x2, x3).reshape(n_samples)
    if y_lims is not None:
        y_values = rescale_to_limits(y_values, y_lims)

    x_frame = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    y_series = pd.Series(y_values, name="y")
    return x_frame, y_series
