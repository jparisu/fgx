"""Regression + categorical feature visualization functions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.explaining.visualing.basing import (
    ensure_categorical_feature,
    ensure_regression_context,
    ensure_single_feature_context,
)
from fgx.explaining.visualing.common import (
    ensure_non_empty_series,
    grid_feature_values,
    merge_params,
    output_real_predictions,
    output_stacked_prediction,
    real_feature_values,
    stacked_targets_matrix,
    weighted_average,
)
from fgx.explaining.visualing.prediction_distributions import build_prediction_distribution_plotter
from fgx.explaining.visualing.proportions import (
    distribution,
    feature_values,
    histogram,
    locality_accumulation,
)
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting.d2.derivating import CategoricalBoxPlot_DP2, WeightedScatter_DP2
from fgx.visualizing.dataplotting.d2.primitiving import Line_DP2, Scatter_DP2
from fgx.visualizing.dataplotting.primitiving import DP_Collection


def real_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    params: Mapping[str, Any] | None = None,
) -> Scatter_DP2:
    """Return real model predictions for dataset samples as a scatter plot (compat API)."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    data_feature_values = np.asarray(real_feature_values(context, feature))
    y_values, _ = output_real_predictions(context=context, output=0)

    merged_params = merge_params(
        {
            "alpha": 0.6,
            "markersize": 5.0,
            "label": "real predictions",
        },
        params,
    )
    return Scatter_DP2(x=data_feature_values, y=y_values, params=merged_params)


def real_predictions_boxplot(
    context: ExplanationContext,
    feature: str,
    *,
    params: Mapping[str, Any] | None = None,
) -> CategoricalBoxPlot_DP2:
    """Return per-category box plot of real model predictions."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    data_feature_values = np.asarray(real_feature_values(context, feature))
    y_values, _ = output_real_predictions(context=context, output=0)

    grouped_values = [ensure_non_empty_series(y_values[data_feature_values == category]) for category in categories]

    merged_params = merge_params(
        {
            "alpha": 0.5,
            "label": "real predictions",
            "showfliers": False,
        },
        params,
    )
    return CategoricalBoxPlot_DP2(categories=categories.tolist(), values=grouped_values, params=merged_params)


def individual_explanations(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> WeightedScatter_DP2:
    """Return weighted scatter points for each sample/category prediction."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=0,
    )

    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    x_values = np.tile(categories, pred_matrix.shape[0])
    y_values = pred_matrix.reshape(-1)
    weights = weight_matrix.reshape(-1)

    merged_params = merge_params(
        {
            "alpha": 0.7,
            "markersize": 9.0,
            "label": "individual explanations",
        },
        params,
    )
    return WeightedScatter_DP2(x=x_values, y=y_values, weights=weights, params=merged_params)


def line_individual_explanations(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Return subtle per-sample lines joining category predictions in configured order."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=0,
    )

    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    base_params = merge_params(
        {
            "color": "gray",
            "linewidth": 1.0,
            "alpha": 0.2,
            "label": "individual links",
        },
        params,
    )

    collection = DP_Collection(single_label=True)
    for sample_idx in range(pred_matrix.shape[0]):
        sample_params = dict(base_params)

        sample_weight = float(np.mean(weight_matrix[sample_idx]))
        sample_weight = float(np.clip(sample_weight, 0.0, 1.0))
        alpha = sample_params.get("alpha")
        if alpha is None:
            sample_params["alpha"] = 0.1 + 0.4 * sample_weight
        else:
            sample_params["alpha"] = float(np.clip(float(alpha) * (0.25 + 0.75 * sample_weight), 0.0, 1.0))

        collection.add(Line_DP2(x=categories, y=pred_matrix[sample_idx], params=sample_params))

    return collection


def averaging_explanation(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> CategoricalBoxPlot_DP2:
    """Return per-category weighted-average predictions with width scaled by locality mass."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=0,
    )

    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    avg_values = weighted_average(values=pred_matrix, weights=weight_matrix)
    total_weight = np.sum(weight_matrix, axis=0)

    if np.allclose(total_weight, 0.0):
        normalized_weight = np.ones_like(total_weight)
    else:
        max_weight = float(np.max(total_weight))
        normalized_weight = total_weight / max_weight

    widths = 0.2 + 0.8 * normalized_weight
    grouped_values = [np.asarray([avg_values[idx]], dtype=float) for idx in range(avg_values.shape[0])]

    merged_params = merge_params(
        {
            "alpha": 0.6,
            "label": "averaging explanation",
            "showfliers": False,
        },
        params,
    )
    return CategoricalBoxPlot_DP2(
        categories=categories.tolist(),
        values=grouped_values,
        params=merged_params,
        widths=widths.tolist(),
    )


# Explicit aliases
scatter_individual_explanations = individual_explanations
individual_predictions = line_individual_explanations


def averaging_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> Scatter_DP2:
    """Return locality-weighted average prediction by category as scatter (compat API)."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=0,
    )
    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)
    y_values = weighted_average(values=pred_matrix, weights=weight_matrix)

    merged_params = merge_params(
        {
            "color": "blue",
            "markersize": 7.0,
            "label": "averaging explanation",
        },
        params,
    )
    return Scatter_DP2(x=categories, y=y_values, params=merged_params)


def prediction_distributions(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Return one vertical KDE profile per category over prediction values."""
    ensure_regression_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    x_values = np.arange(categories.shape[0], dtype=float)
    stacked_predictions, stacked_weights, _ = output_stacked_prediction(
        context=context,
        output=0,
        locality_technique=locality_technique,
        grade=0,
    )
    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)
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


__all__ = [
    "averaging_explanation",
    "averaging_predictions",
    "distribution",
    "feature_values",
    "histogram",
    "individual_explanations",
    "individual_predictions",
    "line_individual_explanations",
    "locality_accumulation",
    "prediction_distributions",
    "real_predictions",
    "real_predictions_boxplot",
    "scatter_individual_explanations",
]
