"""Synthetic toy classification dataset asset."""

from __future__ import annotations

from collections.abc import Callable
from math import pi

import numpy as np
from numpy.random import default_rng
from pandas import DataFrame, Series

from fgx.datasetting._toy_generator import (
    _default_f,
    _resolve_limits,
    _resolve_norm,
    _transform,
    generate_2d,
)
from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset


class ToyClassificationDatasetAsset(ClassificationDatasetAsset):
    """Synthetic toy binary-classification dataset with three named features x1, x2, x3.

    Feature columns are always x1, x2, x3; the target column is y (0 or 1).
    The classification target is derived by thresholding a regression signal: points
    where ``f(x1, x2, x3) + noise > threshold`` are labeled 1, the rest 0.

    Args:
        n: Number of samples.
        seed: Random seed for reproducibility; None for non-deterministic output.
        corr: Pearson correlation between x1 and x2, in [-1, 1].
        distribution: Normality mixture in [0, 1]; 0 = uniform, 1 = normal.
            A single float applies to all features; a dict maps per feature name.
        x_limits: Value range for features; default is (-π, π).
            A tuple applies to all features; a dict maps per feature name.
        f: Regression signal function with signature ``(x1, x2, x3) -> float``.
            Defaults to ``sin(x1) + x2``.
        noise: Standard deviation of normal noise applied before thresholding.
        threshold: Cut-off applied to the regression signal; signal > threshold → class 1.
    """

    def __init__(
        self,
        n: int = 120,
        seed: int | None = 42,
        corr: float = 0.0,
        distribution: float | dict[str, float] = 0.5,
        x_limits: tuple[float, float] | dict[str, tuple[float, float]] = (-pi, pi),
        f: Callable[[float, float, float], float] | None = None,
        noise: float = 0.0,
        threshold: float = 0.0,
    ) -> None:
        if n <= 0:
            raise ValueError("n must be greater than zero")
        if not -1.0 <= corr <= 1.0:
            raise ValueError("corr must be in [-1, 1]")
        if noise < 0.0:
            raise ValueError("noise must be non-negative")

        x1_norm = _resolve_norm(distribution, "x1")
        x2_norm = _resolve_norm(distribution, "x2")
        x3_norm = _resolve_norm(distribution, "x3")
        x1_lo, x1_hi = _resolve_limits(x_limits, "x1")
        x2_lo, x2_hi = _resolve_limits(x_limits, "x2")
        x3_lo, x3_hi = _resolve_limits(x_limits, "x3")

        target_f: Callable[[float, float, float], float] = f if f is not None else _default_f
        rng = default_rng(seed)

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

        signal = np.array(
            [
                target_f(float(a), float(b), float(c))
                for a, b, c in zip(x1_vals, x2_vals, x3_vals, strict=True)
            ],
            dtype=float,
        )
        if noise > 0.0:
            signal = signal + rng.normal(0.0, noise, n)

        y_vals = (signal > threshold).astype(int)

        super().__init__(
            feature_data=DataFrame({"x1": x1_vals, "x2": x2_vals, "x3": x3_vals}),
            target_data=Series(y_vals, name="y"),
            target_name="y",
            dataset_name="toy_classification",
            class_names=["class_0", "class_1"],
        )
