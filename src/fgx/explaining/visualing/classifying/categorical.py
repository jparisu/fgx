"""Classification + categorical feature visualization functions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.explaining.visualing.basing import (
    ensure_categorical_feature,
    ensure_classification_context,
    ensure_single_feature_context,
)
from fgx.explaining.visualing.common import (
    encode_categories,
    grid_feature_values,
    layer_colors,
    merge_params,
    output_real_predictions,
    output_stacked_prediction,
    real_feature_values,
    resolve_output,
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
from fgx.visualizing.dataplotting.d2.derivating import WeightedStackHistogram_DP2
from fgx.visualizing.dataplotting.d2.primitiving import Line_DP2, Scatter_DP2
from fgx.visualizing.dataplotting.primitiving import DP_Collection


def real_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Return real probabilities for one output, colored by predicted class."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    x_values = np.asarray(real_feature_values(context, feature))
    y_values, output_name = output_real_predictions(context=context, output=output)
    probabilities = context.get_configuration().base.get_real_predictions()
    probability_matrix = np.column_stack([np.asarray(prob, dtype=float) for prob in probabilities])
    predicted_class_idx = np.argmax(probability_matrix, axis=1)
    output_names = context.output_names()
    output_colors = layer_colors(output_names, None)

    shared_params = merge_params(
        {
            "alpha": 0.6,
            "markersize": 5.0,
        },
        params,
    )
    shared_params.pop("color", None)
    shared_params.pop("label", None)

    collection = DP_Collection(single_label=False)
    for class_idx, class_name in enumerate(output_names):
        class_mask = predicted_class_idx == class_idx
        if not bool(np.any(class_mask)):
            continue
        class_params = merge_params(
            {
                "color": output_colors[class_idx],
                "label": f"{class_name} ({output_name})",
            },
            shared_params,
        )
        collection.add(Scatter_DP2(x=x_values[class_mask], y=y_values[class_mask], params=class_params))

    if not collection.plotters:
        fallback_params = merge_params(
            {
                "alpha": 0.6,
                "markersize": 5.0,
                "label": f"real predictions ({output_name})",
            },
            params,
        )
        collection.add(Scatter_DP2(x=x_values, y=y_values, params=fallback_params))

    return collection


def real_predictions_stacked(
    context: ExplanationContext,
    feature: str,
    *,
    colors_by_output: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
) -> WeightedStackHistogram_DP2:
    """Return stacked class-probability histograms per feature category."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    encoded_data = encode_categories(
        values=np.asarray(real_feature_values(context, feature)),
        categories=categories,
    )

    probabilities = context.get_configuration().base.get_real_predictions()
    output_names = context.output_names()
    colors = layer_colors(output_names, colors_by_output)

    layer_params: list[dict[str, Any]] = []
    for output_name, color in zip(output_names, colors):
        defaults = {
            "bins": int(categories.shape[0]),
            "alpha": 0.85,
            "color": color,
            "label": output_name,
        }
        layer_params.append(merge_params(defaults, params))

    return WeightedStackHistogram_DP2(
        values=[encoded_data for _ in output_names],
        weights=[np.asarray(probability, dtype=float) for probability in probabilities],
        params=layer_params,
    )


def individual_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Return subtle per-sample lines over categories for a selected class output."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    stacked_predictions, stacked_weights, output_name = output_stacked_prediction(
        context=context,
        output=output,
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
            "marker": "circle",
            "markersize": 3.0,
            "label": f"individual predictions ({output_name})",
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
    colors_by_output: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
) -> WeightedStackHistogram_DP2:
    """Return stacked histogram of locality-weighted average class probabilities by category."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    encoded_categories = encode_categories(values=categories, categories=categories)

    explanation = context.predictions(locality_technique=locality_technique, grade=0)
    output_names = explanation.output_names()

    stacked_weights = explanation.get_locality_weights()
    if stacked_weights is None:
        stacked_weights = context.locality_weights(locality_technique)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    averaged_probabilities: list[np.ndarray] = []
    for output_name in output_names:
        pred_matrix = stacked_targets_matrix(explanation.get_output(output_name))
        averaged_probabilities.append(weighted_average(values=pred_matrix, weights=weight_matrix))

    colors = layer_colors(output_names, colors_by_output)
    layer_params: list[dict[str, Any]] = []
    for output_name, color in zip(output_names, colors):
        defaults = {
            "bins": int(categories.shape[0]),
            "alpha": 0.85,
            "color": color,
            "label": output_name,
        }
        layer_params.append(merge_params(defaults, params))

    return WeightedStackHistogram_DP2(
        values=[encoded_categories for _ in output_names],
        weights=averaged_probabilities,
        params=layer_params,
    )


def averaging_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> Scatter_DP2:
    """Return locality-weighted average probabilities by category for one output (compat API)."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    output_idx, output_name = resolve_output(context, output)

    explanation = context.predictions(locality_technique=locality_technique, grade=0)
    stacked_weights = explanation.get_locality_weights()
    if stacked_weights is None:
        stacked_weights = context.locality_weights(locality_technique)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    pred_matrix = stacked_targets_matrix(explanation.get_output(output_name))
    y_values = weighted_average(values=pred_matrix, weights=weight_matrix)

    merged_params = merge_params(
        {
            "color": layer_colors(context.output_names(), None)[output_idx],
            "markersize": 7.0,
            "label": f"averaging prediction ({output_name})",
        },
        params,
    )
    return Scatter_DP2(x=categories, y=y_values, params=merged_params)


def prediction_distributions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    grade: int = 0,
    params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Return one vertical KDE profile per category for the selected class output."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_categorical_feature(context, feature)

    categories = np.asarray(grid_feature_values(context, feature))
    x_values = np.arange(categories.shape[0], dtype=float)

    stacked_predictions, stacked_weights, output_name = output_stacked_prediction(
        context=context,
        output=output,
        locality_technique=locality_technique,
        grade=grade,
    )
    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)
    real_predictions, _ = output_real_predictions(context=context, output=output)

    return build_prediction_distribution_plotter(
        x_values=x_values,
        prediction_matrix=pred_matrix,
        weight_matrix=weight_matrix,
        real_prediction_values=real_predictions,
        label=f"prediction distributions ({output_name})",
        curve_params=params,
        area_params=params,
    )


__all__ = [
    "averaging_explanation",
    "averaging_predictions",
    "distribution",
    "feature_values",
    "histogram",
    "individual_predictions",
    "locality_accumulation",
    "prediction_distributions",
    "real_predictions",
    "real_predictions_stacked",
]
