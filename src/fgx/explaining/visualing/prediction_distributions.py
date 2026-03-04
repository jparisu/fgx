"""Shared builders for vertical prediction-distribution visualizations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from fgx.explaining.visualing.common import merge_params
from fgx.mathing.distributing.sampling.KernelWeightedSamplingDistribution import KernelWeightedSamplingDistribution
from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.kerneling import GaussianKernel
from fgx.visualizing.dataplotting.d2.derivating import VerticalLineWithDensity_DP2
from fgx.visualizing.dataplotting.primitiving import DP_Collection


def _silverman_univariate_kernel(real_values: np.ndarray) -> GaussianKernel:
    samples = np.asarray(real_values, dtype=float).reshape(-1)
    if samples.size == 0:
        raise ValueError("real_values cannot be empty when building prediction distributions.")

    sigma = float(np.std(samples, ddof=0))
    if not np.isfinite(sigma) or sigma <= 0.0:
        spread = float(np.max(samples) - np.min(samples))
        sigma = spread / 1.349 if spread > 0.0 else 1.0

    bandwidth = Bandwidth.reckon_silverman_bandwidth(
        samples=max(1, int(samples.size)),
        sigma=np.asarray([sigma], dtype=float),
    )
    matrix = np.asarray(bandwidth.matrix(), dtype=float).copy()
    if not np.isfinite(matrix[0, 0]) or matrix[0, 0] <= 0.0:
        matrix[0, 0] = 1e-6

    return GaussianKernel(Bandwidth(matrix))


def _prediction_support(values: np.ndarray, real_values: np.ndarray, bandwidth_var: float, points: int) -> np.ndarray:
    all_values = np.concatenate(
        [
            np.asarray(values, dtype=float).reshape(-1),
            np.asarray(real_values, dtype=float).reshape(-1),
        ]
    )
    if all_values.size == 0:
        all_values = np.asarray([0.0], dtype=float)

    y_min = float(np.min(all_values))
    y_max = float(np.max(all_values))
    pad = 4.0 * float(np.sqrt(max(0.0, bandwidth_var)))

    if not np.isfinite(pad) or pad <= 0.0:
        span = y_max - y_min
        pad = 0.05 * span if span > 0.0 else 1.0

    low = y_min - pad
    high = y_max + pad
    if np.isclose(low, high):
        low -= 1.0
        high += 1.0

    return np.linspace(low, high, num=max(32, int(points)), dtype=float)


def _relative_width(x_values: np.ndarray, ratio: float) -> float:
    values = np.asarray(x_values, dtype=float).reshape(-1)
    unique = np.unique(values)
    if unique.size <= 1:
        return float(max(ratio, 1e-6))

    diffs = np.diff(np.sort(unique))
    positive = diffs[diffs > 0.0]
    if positive.size == 0:
        return float(max(ratio, 1e-6))
    return float(max(1e-6, ratio * float(np.min(positive))))


def build_prediction_distribution_plotter(
    *,
    x_values: np.ndarray,
    prediction_matrix: np.ndarray,
    weight_matrix: np.ndarray,
    real_prediction_values: np.ndarray,
    label: str,
    side: Literal["right", "left"] = "right",
    density_points: int = 120,
    width_ratio: float = 0.35,
    line_params: Mapping[str, Any] | None = None,
    curve_params: Mapping[str, Any] | None = None,
    area_params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Build one vertical distribution profile per feature value."""
    x_axis = np.asarray(x_values, dtype=float).reshape(-1)
    preds = np.asarray(prediction_matrix, dtype=float)
    weights = np.asarray(weight_matrix, dtype=float)
    real_preds = np.asarray(real_prediction_values, dtype=float).reshape(-1)

    if preds.shape != weights.shape:
        raise ValueError(
            "prediction_matrix and weight_matrix must have matching shapes; "
            f"got {preds.shape} and {weights.shape}."
        )
    if preds.ndim != 2:
        raise ValueError(f"prediction_matrix must be 2D; got shape {preds.shape}.")
    if preds.shape[1] != x_axis.shape[0]:
        raise ValueError(
            "x_values length must match prediction_matrix columns; "
            f"got {x_axis.shape[0]} and {preds.shape[1]}."
        )

    kernel = _silverman_univariate_kernel(real_preds)
    bandwidth = kernel.bandwidth()
    assert bandwidth is not None
    y_axis = _prediction_support(
        preds,
        real_preds,
        bandwidth_var=float(bandwidth.matrix()[0, 0]),
        points=density_points,
    )

    densities = np.zeros((preds.shape[1], y_axis.shape[0]), dtype=float)
    for idx in range(preds.shape[1]):
        sample_values = preds[:, idx]
        sample_weights = weights[:, idx]
        total_weight = float(np.sum(sample_weights))
        if total_weight <= 0.0:
            continue

        kde = KernelWeightedSamplingDistribution(
            samples=sample_values,
            weights=sample_weights,
            kernel=kernel,
        )
        raw_pdf = np.asarray(kde.pdf(y_axis), dtype=float)
        raw_pdf = np.nan_to_num(raw_pdf, nan=0.0, posinf=0.0, neginf=0.0)
        area = float(np.trapezoid(raw_pdf, y_axis))
        if area > 0.0:
            densities[idx] = raw_pdf / area

    peak = float(np.max(densities)) if densities.size > 0 else 0.0
    if peak > 0.0:
        densities /= peak
    else:
        densities[:] = 0.0

    accumulated = np.sum(weights, axis=0)
    max_accumulated = float(np.max(accumulated)) if accumulated.size > 0 else 0.0
    if max_accumulated > 0.0:
        accumulated = accumulated / max_accumulated
    else:
        accumulated = np.zeros_like(accumulated, dtype=float)

    scaled_densities = densities * accumulated[:, None]
    width = _relative_width(x_axis, ratio=width_ratio)

    merged_line = merge_params(
        {
            "color": "gray",
            "linestyle": "dashed",
            "linewidth": 0.9,
            "alpha": 0.8,
        },
        line_params,
    )
    merged_curve = merge_params(
        {
            "color": "blue",
            "linewidth": 1.2,
            "alpha": 0.9,
        },
        curve_params,
    )
    merged_area = merge_params(
        {
            "color": "blue",
            "fillcolor": "blue",
            "fill_alpha": 0.22,
            "linewidth": 0.0,
            "alpha": 0.0,
            "label": label,
        },
        area_params,
    )

    collection = DP_Collection(single_label=True)
    for idx, x_value in enumerate(x_axis):
        collection.add(
            VerticalLineWithDensity_DP2(
                x=float(x_value),
                y=y_axis,
                density=scaled_densities[idx],
                width=width,
                side=side,
                line_params=merged_line,
                curve_params=merged_curve,
                area_params=merged_area,
            )
        )
    return collection
