"""Shared builders for 3D prediction-distribution visualizations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.mathing.distributing.sampling.KernelWeightedSamplingDistribution import KernelWeightedSamplingDistribution
from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.kerneling import GaussianKernel
from fgx.visualizing.dataplotting.d3.derivating import ParallelCurveAreas_DP3


def _silverman_univariate_kernel(real_values: np.ndarray) -> GaussianKernel:
    samples = np.asarray(real_values, dtype=float).reshape(-1)
    if samples.size == 0:
        raise ValueError("real_values cannot be empty when building 3D prediction distributions.")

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


def build_prediction_distribution_3d_plotter(
    *,
    x_values: np.ndarray,
    prediction_matrix: np.ndarray,
    weight_matrix: np.ndarray,
    real_prediction_values: np.ndarray,
    label: str,
    theme: str = "cool",
    density_points: int = 140,
    curve_stride: int = 1,
    azimuth: float = 45.0,
    elevation: float = 25.0,
    line_params: Mapping[str, Any] | None = None,
    area_params: Mapping[str, Any] | None = None,
    plane_line_xy: tuple[np.ndarray, np.ndarray] | None = None,
    plane_scatter_xy: tuple[np.ndarray, np.ndarray] | None = None,
    plane_line_params: Mapping[str, Any] | None = None,
    plane_scatter_params: Mapping[str, Any] | None = None,
) -> ParallelCurveAreas_DP3:
    """Build 3D parallel prediction PDFs with per-curve area proportional to locality mass."""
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
    if int(curve_stride) < 1:
        raise ValueError(f"curve_stride must be >= 1. Got {curve_stride}.")

    stride = int(curve_stride)
    if stride > 1 and x_axis.shape[0] > 1:
        keep_idx = np.arange(0, x_axis.shape[0], stride, dtype=int)
        if keep_idx[-1] != x_axis.shape[0] - 1:
            keep_idx = np.append(keep_idx, x_axis.shape[0] - 1)
        x_axis = x_axis[keep_idx]
        preds = preds[:, keep_idx]
        weights = weights[:, keep_idx]

    kernel = _silverman_univariate_kernel(real_preds)
    bandwidth = kernel.bandwidth()
    assert bandwidth is not None
    y_axis = _prediction_support(
        values=preds,
        real_values=real_preds,
        bandwidth_var=float(bandwidth.matrix()[0, 0]),
        points=density_points,
    )

    z_matrix = np.zeros((preds.shape[1], y_axis.shape[0]), dtype=float)
    for idx in range(preds.shape[1]):
        sample_values = preds[:, idx]
        sample_weights = weights[:, idx]
        if float(np.sum(sample_weights)) <= 0.0:
            continue

        kde = KernelWeightedSamplingDistribution(samples=sample_values, weights=sample_weights, kernel=kernel)
        raw_pdf = np.asarray(kde.pdf(y_axis), dtype=float)
        raw_pdf = np.nan_to_num(raw_pdf, nan=0.0, posinf=0.0, neginf=0.0)
        area = float(np.trapezoid(raw_pdf, y_axis))
        if area > 0.0:
            z_matrix[idx] = raw_pdf / area

    peak = float(np.max(z_matrix)) if z_matrix.size > 0 else 0.0
    if peak > 0.0:
        z_matrix /= peak

    accumulated = np.sum(weights, axis=0)
    max_accumulated = float(np.max(accumulated)) if accumulated.size > 0 else 0.0
    if max_accumulated > 0.0:
        accumulated = accumulated / max_accumulated
    else:
        accumulated = np.zeros_like(accumulated, dtype=float)

    z_matrix *= accumulated[:, None]

    return ParallelCurveAreas_DP3(
        x_values=x_axis,
        y_axis=y_axis,
        z_matrix=z_matrix,
        label=label,
        theme=theme,
        azimuth=azimuth,
        elevation=elevation,
        line_params=line_params,
        area_params=area_params,
        plane_line_xy=plane_line_xy,
        plane_scatter_xy=plane_scatter_xy,
        plane_line_params=plane_line_params,
        plane_scatter_params=plane_scatter_params,
    )
