"""Toy classification dataset generators."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from fgx.mathing.randoming.RandomGenerator import RandomGenerator
from fgx.resourcing.dataseting.regression.toy_regression_dataset import toy_regression_dataset


def toy_classification_dataset(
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
    target_function: Callable[..., np.ndarray] = (lambda x1, x2, x3: np.sin(x1) + x2 + np.where(x3 > 0.5, 1.0, -1.0)),
    threshold_proportion: float = 0.5,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create a binary classification toy dataset from toy regression output.

    Args:
        n_samples: Number of generated samples.
        x1_limits: Value limits for ``x1``.
        x2_limits: Value limits for ``x2``.
        y_limits: Optional target limits before binarization.
        rng: Random generator. If ``None``, deterministic default is used.
        uniformity_x1: Marginal spread control for ``x1`` in ``[0, 1]``.
        uniformity_x2: Marginal spread control for ``x2`` in ``[0, 1]``.
        correlation: Approximate latent correlation in ``[-1, 1]``.
        x3_balance: Probability of ``x3=1`` in ``[0, 1]``.
        x3_correlation: Approximate latent correlation strength in ``[-1, 1]``
            between ``x3`` and ``x1``.
        target_function: Regression signal used before thresholding. It can
            accept either ``(x1, x2)`` or ``(x1, x2, x3)``.
        threshold_proportion: Quantile in ``[0, 1]`` to split classes.

    Returns:
        ``(X, y)`` where ``y`` contains binary labels ``{0, 1}``.

    Raises:
        ValueError: If ``threshold_proportion`` is outside ``[0, 1]``.
    """
    if not 0.0 <= threshold_proportion <= 1.0:
        raise ValueError(f"threshold_proportion must be in [0,1]. Got {threshold_proportion}.")

    x_frame, y_regression = toy_regression_dataset(
        n_samples=n_samples,
        x1_limits=x1_limits,
        x2_limits=x2_limits,
        y_limits=y_limits,
        rng=rng,
        uniformity_x1=uniformity_x1,
        uniformity_x2=uniformity_x2,
        correlation=correlation,
        x3_balance=x3_balance,
        x3_correlation=x3_correlation,
        target_function=target_function,
    )

    threshold = float(y_regression.quantile(threshold_proportion))
    y_class = (y_regression > threshold).astype(int)
    y_class.name = "y"
    return x_frame, y_class
