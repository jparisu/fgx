"""Regression + numeric feature visualization functions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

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
    real_feature_values,
    stacked_targets_matrix,
    weighted_average,
)
from fgx.explaining.visualing.proportions import (
    distribution,
    feature_values,
    histogram,
    locality_accumulation,
)
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting import DataPlotter
from fgx.visualizing.dataplotting.d2.derivating import (
    WeightedOpacityLine_DP2,
    WeightedScatter_DP2,
    WeightedWidthLine_DP2,
)
from fgx.visualizing.dataplotting.d2.primitiving import LineSet_DP2, Scatter_DP2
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
            "linewidth": 1.0,
            "alpha": 0.7,
            "label": "individual explanations",
        },
        params,
    )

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
            "linewidth": 4.0,
            "label": "averaging explanation",
        },
        params,
    )
    return WeightedWidthLine_DP2(x=x_values, y=y_values, weights=total_weights, params=merged_params)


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
    "real_predictions",
    "scatter_individual_explanations",
]
