"""Classification + numeric feature visualization functions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.explaining.visualing.basing import (
    ensure_classification_context,
    ensure_numeric_feature,
    ensure_single_feature_context,
)
from fgx.explaining.visualing.common import (
    accumulated_weights,
    grid_feature_values,
    histogram_bins,
    is_binary_partition_weights,
    layer_colors,
    merge_params,
    output_real_predictions,
    output_stacked_prediction,
    partition_average_segments,
    prediction_explanation,
    real_feature_values,
    stacked_targets_matrix,
    weighted_average,
    weighted_sum,
)
from fgx.explaining.visualing.prediction_distributions import build_prediction_distribution_plotter
from fgx.explaining.visualing.proportions import (
    distribution,
    feature_values,
    histogram,
    locality_accumulation,
)
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting import DataPlotter
from fgx.visualizing.dataplotting.d2.derivating import (
    AccumulatedArea_DP2,
    OverlapHistogram_DP2,
    WeightedColorOpacityLine_DP2,
    WeightedColorWidthLine_DP2,
    WeightedOpacityAccumulatedArea_DP2,
    WeightedStackHistogram_DP2,
)
from fgx.visualizing.dataplotting.d2.primitiving import LineSet_DP2, Scatter_DP2
from fgx.visualizing.dataplotting.primitiving import DP_Collection


def _hist_layer_params(
    output_names: list[str],
    *,
    bins: int,
    alpha: float,
    colors_by_output: Mapping[str, str] | None,
    shared: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    colors = layer_colors(output_names, colors_by_output)
    layer_params: list[dict[str, Any]] = []
    for output_name, color in zip(output_names, colors):
        defaults = {
            "bins": bins,
            "alpha": alpha,
            "color": color,
            "label": output_name,
        }
        layer_params.append(merge_params(defaults, shared))
    return layer_params


def _probability_layer_matrix(
    *,
    explanation: Any,
    output_names: list[str],
    weight_matrix: np.ndarray,
) -> np.ndarray:
    """Return class-probability layers that remain normalized across x-values."""
    total_weights = accumulated_weights(weight_matrix)
    zero_support = total_weights <= 0.0

    layers: list[np.ndarray] = []
    for output_name in output_names:
        pred_matrix = stacked_targets_matrix(explanation.get_output(output_name))
        layer = weighted_average(values=pred_matrix, weights=weight_matrix)
        if bool(np.any(zero_support)):
            layer = layer.copy()
            layer[zero_support] = np.mean(pred_matrix, axis=0)[zero_support]
        layers.append(layer)

    layer_matrix = np.asarray(layers, dtype=float)
    totals = np.sum(layer_matrix, axis=0)
    positive_mask = totals > 0.0
    layer_matrix[:, positive_mask] = layer_matrix[:, positive_mask] / totals[positive_mask]
    return layer_matrix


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
    ensure_numeric_feature(context, feature)

    x_values = np.asarray(real_feature_values(context, feature), dtype=float)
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
    bins: int | None = None,
    colors_by_output: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
) -> WeightedStackHistogram_DP2:
    """Return stacked weighted histograms of class probabilities over feature values."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    x_values = np.asarray(real_feature_values(context, feature), dtype=float)
    probabilities = context.get_configuration().base.get_real_predictions()
    output_names = context.output_names()

    resolved_bins = histogram_bins(context=context, feature=feature, bins=bins)
    layer_params = _hist_layer_params(
        output_names,
        bins=resolved_bins,
        alpha=0.85,
        colors_by_output=colors_by_output,
        shared=params,
    )

    return WeightedStackHistogram_DP2(
        values=[x_values for _ in output_names],
        weights=[np.asarray(prob, dtype=float) for prob in probabilities],
        params=layer_params,
    )


def real_predictions_overlap(
    context: ExplanationContext,
    feature: str,
    *,
    bins: int | None = None,
    colors_by_output: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
) -> OverlapHistogram_DP2:
    """Return overlap weighted histograms of class probabilities over feature values."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    x_values = np.asarray(real_feature_values(context, feature), dtype=float)
    probabilities = context.get_configuration().base.get_real_predictions()
    output_names = context.output_names()

    resolved_bins = histogram_bins(context=context, feature=feature, bins=bins)
    layer_params = _hist_layer_params(
        output_names,
        bins=resolved_bins,
        alpha=0.35,
        colors_by_output=colors_by_output,
        shared=params,
    )

    return OverlapHistogram_DP2(
        values=[x_values for _ in output_names],
        weights=[np.asarray(prob, dtype=float) for prob in probabilities],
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
    """Return one weighted-opacity line per sample for a selected output."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    stacked_predictions, stacked_weights, output_name = output_stacked_prediction(
        context=context,
        output=output,
        locality_technique=locality_technique,
        grade=0,
    )

    x_values = np.asarray(grid_feature_values(context, feature), dtype=float)
    output_names = context.output_names()
    output_idx = output_names.index(output_name)
    output_colors = layer_colors(output_names, None)
    high_color = output_colors[output_idx]
    low_color = output_colors[1 - output_idx] if len(output_colors) == 2 else "gray"
    base_params = merge_params(
        {
            "linewidth": 1.0,
            "alpha": 0.7,
            "label": f"individual predictions ({output_name})",
        },
        params,
    )

    collection = DP_Collection(single_label=True)
    for sample_idx in range(stacked_predictions.n_planes()):
        y_values = np.asarray(stacked_predictions.targets[sample_idx], dtype=float).reshape(-1)
        weights = np.asarray(stacked_weights.targets[sample_idx], dtype=float).reshape(-1)
        collection.add(
            WeightedColorOpacityLine_DP2(
                x=x_values,
                y=y_values,
                weights=weights,
                params=base_params,
                color_values=y_values,
                low_color=low_color,
                high_color=high_color,
                value_min=0.0,
                value_max=1.0,
            )
        )

    return collection


def averaging_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    marginal_bins_as_lines: bool = False,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return locality-weighted average probability curve for one selected output."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    stacked_predictions, stacked_weights, output_name = output_stacked_prediction(
        context=context,
        output=output,
        locality_technique=locality_technique,
        grade=0,
    )

    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    x_values = np.asarray(grid_feature_values(context, feature), dtype=float)
    y_values = weighted_average(values=pred_matrix, weights=weight_matrix)
    total_weights = accumulated_weights(weight_matrix)
    output_names = context.output_names()
    output_idx = output_names.index(output_name)
    output_colors = layer_colors(output_names, None)
    high_color = output_colors[output_idx]
    low_color = output_colors[1 - output_idx] if len(output_colors) == 2 else "gray"

    if marginal_bins_as_lines and is_binary_partition_weights(weight_matrix):
        segments = partition_average_segments(values=pred_matrix, weights=weight_matrix, x_values=x_values)
        if segments:
            merged_line_set = merge_params(
                {
                    "color": "blue",
                    "linewidth": 1.2,
                    "alpha": 0.6,
                    "label": f"averaging prediction ({output_name}, marginal bins)",
                },
                params,
            )
            return LineSet_DP2(segments=segments, params=merged_line_set)

    merged_params = merge_params(
        {
            "color": "blue",
            "linewidth": 4.0,
            "label": f"averaging prediction ({output_name})",
        },
        params,
    )
    return WeightedColorWidthLine_DP2(
        x=x_values,
        y=y_values,
        weights=total_weights,
        params=merged_params,
        color_values=y_values,
        low_color=low_color,
        high_color=high_color,
        value_min=0.0,
        value_max=1.0,
    )


def averaging_explanation(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    grade: int = 0,
    colors_by_output: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
) -> AccumulatedArea_DP2:
    """Return stacked-area class probabilities weighted by locality over the feature grid."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    local_params = dict(params) if params is not None else {}
    if colors_by_output is None and "colors_by_output" in local_params:
        raw_colors = local_params.pop("colors_by_output")
        if isinstance(raw_colors, Mapping):
            colors_by_output = {str(k): str(v) for k, v in raw_colors.items()}

    explanation = prediction_explanation(context=context, locality_technique=locality_technique, grade=grade)
    output_names = explanation.output_names()

    stacked_weights = explanation.get_locality_weights()
    if stacked_weights is None:
        stacked_weights = context.locality_weights(locality_technique)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    x_values = np.asarray(grid_feature_values(context, feature), dtype=float)
    class_weighted_sums: list[np.ndarray] = []
    for output_name in output_names:
        pred_matrix = stacked_targets_matrix(explanation.get_output(output_name))
        class_weighted_sums.append(weighted_sum(values=pred_matrix, weights=weight_matrix))

    total_weights = accumulated_weights(weight_matrix)
    max_total_weight = float(np.max(total_weights)) if total_weights.size > 0 else 0.0
    if max_total_weight > 0.0:
        ys = [class_sum / max_total_weight for class_sum in class_weighted_sums]
    else:
        ys = [np.zeros_like(class_sum, dtype=float) for class_sum in class_weighted_sums]

    colors = layer_colors(output_names, colors_by_output)
    area_params: list[dict[str, Any]] = []
    for output_name, color in zip(output_names, colors):
        defaults = {
            "color": color,
            "fillcolor": color,
            "fill_alpha": 1.0,
            "linewidth": 1.0,
            "label": output_name,
        }
        area_params.append(merge_params(defaults, local_params))

    return AccumulatedArea_DP2(x=x_values, ys=ys, params=area_params)


def faded_averaging_explanation(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    grade: int = 0,
    colors_by_output: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
) -> WeightedOpacityAccumulatedArea_DP2:
    """Return stacked class probabilities with opacity driven by locality mass."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    local_params = dict(params) if params is not None else {}
    if colors_by_output is None and "colors_by_output" in local_params:
        raw_colors = local_params.pop("colors_by_output")
        if isinstance(raw_colors, Mapping):
            colors_by_output = {str(k): str(v) for k, v in raw_colors.items()}

    explanation = prediction_explanation(context=context, locality_technique=locality_technique, grade=grade)
    output_names = explanation.output_names()

    stacked_weights = explanation.get_locality_weights()
    if stacked_weights is None:
        stacked_weights = context.locality_weights(locality_technique)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    x_values = np.asarray(grid_feature_values(context, feature), dtype=float)
    ys = _probability_layer_matrix(
        explanation=explanation,
        output_names=output_names,
        weight_matrix=weight_matrix,
    )
    total_weights = accumulated_weights(weight_matrix)

    colors = layer_colors(output_names, colors_by_output)
    area_params: list[dict[str, Any]] = []
    for output_name, color in zip(output_names, colors):
        defaults = {
            "color": color,
            "fillcolor": color,
            "fill_alpha": 0.7,
            "linewidth": 1.0,
            "label": output_name,
        }
        area_params.append(merge_params(defaults, local_params))

    return WeightedOpacityAccumulatedArea_DP2(
        x=x_values,
        ys=[layer for layer in ys],
        weights=total_weights,
        params=area_params,
    )


def prediction_distributions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    grade: int = 0,
    params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Return one vertical KDE profile per feature value for the selected class output."""
    ensure_classification_context(context)
    ensure_single_feature_context(context, feature)
    ensure_numeric_feature(context, feature)

    stacked_predictions, stacked_weights, output_name = output_stacked_prediction(
        context=context,
        output=output,
        locality_technique=locality_technique,
        grade=grade,
    )
    pred_matrix = stacked_targets_matrix(stacked_predictions)
    weight_matrix = stacked_targets_matrix(stacked_weights)

    x_values = np.asarray(grid_feature_values(context, feature), dtype=float)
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
    "faded_averaging_explanation",
    "feature_values",
    "histogram",
    "individual_predictions",
    "locality_accumulation",
    "prediction_distributions",
    "real_predictions",
    "real_predictions_overlap",
    "real_predictions_stacked",
]
