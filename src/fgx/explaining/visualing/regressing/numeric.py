"""Regression + numeric feature visualization functions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.coring.FGXplanation import FGXplanation
from fgx.explaining.visualing.basing import (
    ensure_numeric_feature,
    ensure_regression_context,
    ensure_single_feature_context,
)
from fgx.explaining.visualing.common import (
    accumulated_weights,
    grid_feature_values,
    is_binary_partition_weights,
    merge_params,
    output_real_predictions,
    output_stacked_prediction,
    partition_average_segments,
    prediction_explanation,
    real_feature_values,
    stacked_targets_matrix,
    weighted_average,
)
from fgx.explaining.visualing.prediction_distributions import build_prediction_distribution_plotter
from fgx.explaining.visualing.prediction_distributions_3d import (
    build_prediction_distribution_3d_plotter,
)
from fgx.explaining.visualing.proportions import (
    distribution,
    feature_values,
    histogram,
    locality_accumulation,
)
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting import DataPlotter, DataPlotter3D
from fgx.visualizing.dataplotting.d2.derivating import (
    StdSigmaBands_DP2,
    WeightedOpacityLine_DP2,
    WeightedScatter_DP2,
    WeightedWidthLine_DP2,
)
from fgx.visualizing.dataplotting.d2.primitiving import LineParams, LineSet_DP2, Scatter_DP2
from fgx.visualizing.dataplotting.primitiving import DP_Collection


def real_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    params: Mapping[str, Any] | None = None,
) -> Scatter_DP2:
    """Return real model predictions for dataset samples as a scatter plot."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    x_values = np.asarray(real_feature_values(context, feature), dtype=float)
    y_values, _ = output_real_predictions(context=context, output=0)

    merged_params = merge_params(
        {
            "alpha": 0.6,
            "markersize": 5.0,
            "label": "real predictions",
        },
        params,
    )
    return Scatter_DP2(x=x_values, y=y_values, params=merged_params)


def individual_explanations(
    context: ExplanationContext,
    feature: str,
    *,
    grade: int = 0,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Return one weighted-opacity line per dataset sample over grid feature values."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=grade,
    )

    x_values = np.asarray(grid_feature_values(context, feature), dtype=float)

    base_params = merge_params(
        {
            "color": "gray",
            "linewidth": 0.5,
            "alpha": 0.8,
            "label": "individual explanations",
        },
        params,
    )

    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    # For marginal partitioning, render each sample as disconnected bin-segments so
    # cuts align with partition boundaries and with marginal averaged segments.
    if locality_technique == "marginal" and is_binary_partition_weights(weight_matrix):
        collection = DP_Collection(single_label=True)
        for sample_idx in range(pred_matrix.shape[0]):
            y_values = np.asarray(pred_matrix[sample_idx], dtype=float).reshape(-1)
            weights = np.asarray(weight_matrix[sample_idx], dtype=float).reshape(-1)
            active = np.flatnonzero(np.isclose(weights, 1.0, atol=1e-10))
            if active.size == 0:
                continue

            split_points = np.where(np.diff(active) != 1)[0] + 1
            groups = np.split(active, split_points)
            segments: list[np.ndarray] = []
            for group in groups:
                x_segment = x_values[group]
                y_segment = y_values[group]
                if x_segment.size == 1:
                    x_segment = np.asarray([x_segment[0], x_segment[0]], dtype=float)
                    y_segment = np.asarray([y_segment[0], y_segment[0]], dtype=float)
                segments.append(np.column_stack((x_segment, y_segment)))

            if segments:
                collection.add(LineSet_DP2(segments=segments, params=base_params))
        return collection

    collection = DP_Collection(single_label=True)
    for sample_idx in range(stacked_predictions.n_planes()):
        y_values = np.asarray(stacked_predictions.targets[sample_idx], dtype=float).reshape(-1)
        weights = np.asarray(stacked_weights.targets[sample_idx], dtype=float).reshape(-1)
        collection.add(WeightedOpacityLine_DP2(x=x_values, y=y_values, weights=weights, params=base_params))
    return collection


def scatter_individual_explanations(
    context: ExplanationContext,
    feature: str,
    *,
    grade: int = 0,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> WeightedScatter_DP2:
    """Return weighted scatter points for all sample-level individual explanations."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=grade,
    )

    x_grid = np.asarray(grid_feature_values(context, feature), dtype=float)
    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    x_values = np.tile(x_grid, pred_matrix.shape[0])
    y_values = pred_matrix.reshape(-1)
    weights = weight_matrix.reshape(-1)

    merged_params = merge_params(
        {
            "alpha": 0.7,
            "markersize": 8.0,
            "label": "individual explanations (scatter)",
        },
        params,
    )
    return WeightedScatter_DP2(x=x_values, y=y_values, weights=weights, params=merged_params)


def averaging_explanation(
    context: ExplanationContext,
    feature: str,
    *,
    grade: int = 0,
    locality_technique: str = "uniform",
    marginal_bins_as_lines: bool = False,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return locality-weighted average prediction curve over feature grid values."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=grade,
    )

    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    x_values = np.asarray(grid_feature_values(context, feature), dtype=float)
    y_values = weighted_average(values=pred_matrix, weights=weight_matrix)
    total_weights = accumulated_weights(weight_matrix)

    if marginal_bins_as_lines and is_binary_partition_weights(weight_matrix):
        segments = partition_average_segments(values=pred_matrix, weights=weight_matrix, x_values=x_values)
        if segments:
            merged_line_set = merge_params(
                {
                    "color": "blue",
                    "linewidth": 1.2,
                    "alpha": 0.6,
                    "label": "averaging explanation (marginal bins)",
                },
                params,
            )
            return LineSet_DP2(segments=segments, params=merged_line_set)

    merged_params = merge_params(
        {
            "color": "blue",
            "linewidth": 2.0,
            "label": "averaging explanation",
        },
        params,
    )
    return WeightedWidthLine_DP2(x=x_values, y=y_values, weights=total_weights, params=merged_params)


def prediction_distributions(
    context: ExplanationContext,
    feature: str,
    *,
    grade: int = 0,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Return one vertical KDE profile per feature value over prediction values."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=grade,
    )
    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    x_values = np.asarray(grid_feature_values(context, feature), dtype=float)
    real_predictions, _ = output_real_predictions(context=context, output=0)

    return build_prediction_distribution_plotter(
        x_values=x_values,
        prediction_matrix=pred_matrix,
        weight_matrix=weight_matrix,
        real_prediction_values=real_predictions,
        label="prediction distributions",
        curve_params=params,
        area_params=params,
    )


def prediction_distributions_3d(
    context: ExplanationContext,
    feature: str,
    *,
    grade: int = 0,
    locality_technique: str = "uniform",
    theme: str = "cool",
    density_points: int = 140,
    azimuth: float = 45.0,
    elevation: float = 25.0,
    show_average_prediction: bool = True,
    show_real_predictions: bool = True,
    curve_stride: int = 1,
    curve_params: Mapping[str, Any] | None = None,
    area_params: Mapping[str, Any] | None = None,
    average_params: Mapping[str, Any] | None = None,
    real_params: Mapping[str, Any] | None = None,
) -> DataPlotter3D:
    """Return a 3D plotter with one locality-weighted prediction PDF per x-feature value.

    Axes semantics:
    - x: study feature values (configured grid)
    - y: prediction values
    - z: weighted prediction PDF

    Args:
        curve_stride: Keep one 3D curve every ``curve_stride`` grid points
            (always preserving the last curve). Use ``1`` to keep all curves.
    """
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=grade,
    )
    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)
    x_values = np.asarray(grid_feature_values(context, feature), dtype=float)
    real_predictions, _ = output_real_predictions(context=context, output=0)

    plane_line_xy: tuple[np.ndarray, np.ndarray] | None = None
    if show_average_prediction:
        y_average = weighted_average(values=pred_matrix, weights=weight_matrix)
        plane_line_xy = (x_values, np.asarray(y_average, dtype=float))

    plane_scatter_xy: tuple[np.ndarray, np.ndarray] | None = None
    if show_real_predictions:
        x_real = np.asarray(real_feature_values(context, feature), dtype=float)
        y_real = np.asarray(real_predictions, dtype=float)
        plane_scatter_xy = (x_real, y_real)

    return build_prediction_distribution_3d_plotter(
        x_values=x_values,
        prediction_matrix=pred_matrix,
        weight_matrix=weight_matrix,
        real_prediction_values=real_predictions,
        label="prediction distributions (3d)",
        theme=theme,
        density_points=density_points,
        curve_stride=curve_stride,
        azimuth=azimuth,
        elevation=elevation,
        line_params=curve_params,
        area_params=area_params,
        plane_line_xy=plane_line_xy,
        plane_scatter_xy=plane_scatter_xy,
        plane_line_params=average_params,
        plane_scatter_params=real_params,
    )


def prediction_sigma_bands(
    context: ExplanationContext,
    feature: str,
    *,
    grade: int = 0,
    locality_technique: str = "uniform",
    n_areas: int = 3,
    sigma_step: float = 1.0,
    opacity_start: float = 0.45,
    opacity_decay: float = 0.65,
    min_opacity: float = 0.05,
    params: Mapping[str, Any] | None = None,
    plot_boundary_lines: bool = False,
    boundary_line_params: Mapping[str, Any] | None = None,
) -> StdSigmaBands_DP2:
    """Return multi-sigma uncertainty bands from per-x weighted prediction distributions."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    explanation = prediction_explanation(
        context=context,
        locality_technique=locality_technique,
        grade=grade,
    )
    x_values = np.asarray(grid_feature_values(context, feature), dtype=float).reshape(-1)

    return prediction_sigma_bands_from_fgxplanation(
        explanation=explanation,
        output=0,
        feature_values=x_values,
        n_areas=n_areas,
        sigma_step=sigma_step,
        opacity_start=opacity_start,
        opacity_decay=opacity_decay,
        min_opacity=min_opacity,
        params=params,
        plot_boundary_lines=plot_boundary_lines,
        boundary_line_params=boundary_line_params,
    )


def prediction_sigma_bands_from_fgxplanation(
    explanation: FGXplanation,
    *,
    output: str | int | None = None,
    feature_values: np.ndarray | None = None,
    n_areas: int = 3,
    sigma_step: float = 1.0,
    opacity_start: float = 0.45,
    opacity_decay: float = 0.65,
    min_opacity: float = 0.05,
    params: Mapping[str, Any] | None = None,
    plot_boundary_lines: bool = False,
    boundary_line_params: LineParams | Mapping[str, Any] | None = None,
) -> StdSigmaBands_DP2:
    """Build sigma bands directly from a ``FGXplanation`` prediction output."""
    stacked_predictions = explanation.get_output(output=output)
    pred_matrix = stacked_targets_matrix(stacked_predictions)

    locality_weights = explanation.get_locality_weights()
    if locality_weights is None:
        weight_matrix = np.ones_like(pred_matrix, dtype=float)
    else:
        weight_matrix = stacked_targets_matrix(locality_weights)

    if feature_values is None:
        grid = stacked_predictions.base
        if len(grid.shape()) != 1:
            raise ValueError(
                "feature_values must be provided when FGXplanation output grid is not 1D. "
                f"Got shape {grid.shape()}."
            )
        x_values = np.asarray(grid[0], dtype=float).reshape(-1)
    else:
        x_values = np.asarray(feature_values, dtype=float).reshape(-1)

    if pred_matrix.shape[1] != x_values.shape[0]:
        raise ValueError(
            "feature_values length must match output target width; "
            f"got {x_values.shape[0]} and {pred_matrix.shape[1]}."
        )
    if weight_matrix.shape != pred_matrix.shape:
        raise ValueError(
            "FGXplanation locality weights shape must match output target shape; "
            f"got {weight_matrix.shape} and {pred_matrix.shape}."
        )

    return StdSigmaBands_DP2(
        x=x_values,
        distributions=pred_matrix,
        weights=weight_matrix,
        n_areas=n_areas,
        sigma_step=sigma_step,
        opacity_start=opacity_start,
        opacity_decay=opacity_decay,
        min_opacity=min_opacity,
        params=params,
        plot_boundary_lines=plot_boundary_lines,
        boundary_line_params=boundary_line_params,
    )


# Backward-compatible aliases
individual_predictions = individual_explanations
averaging_predictions = averaging_explanation


__all__ = [
    "averaging_explanation",
    "averaging_predictions",
    "distribution",
    "feature_values",
    "histogram",
    "individual_explanations",
    "individual_predictions",
    "locality_accumulation",
    "prediction_distributions",
    "prediction_distributions_3d",
    "prediction_sigma_bands",
    "prediction_sigma_bands_from_fgxplanation",
    "real_predictions",
    "scatter_individual_explanations",
]
