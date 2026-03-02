"""Dispatcher helpers selecting visualization functions by model and feature kind."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fgx.explaining.visualing.basing import is_classification_context
from fgx.explaining.visualing.classifying import categorical as classifying_categorical
from fgx.explaining.visualing.classifying import numeric as classifying_numeric
from fgx.explaining.visualing.proportions import distribution, feature_values, histogram, locality_accumulation
from fgx.explaining.visualing.regressing import categorical as regressing_categorical
from fgx.explaining.visualing.regressing import numeric as regressing_numeric
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting import DataPlotter


def _is_numeric_feature(context: ExplanationContext, feature: str) -> bool:
    return context.study_feature_configuration(feature).is_numeric()


def real_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return real-prediction plotter for the selected context and feature kind."""
    if is_classification_context(context):
        if _is_numeric_feature(context, feature):
            return classifying_numeric.real_predictions(context=context, feature=feature, output=output, params=params)
        return classifying_categorical.real_predictions(
            context=context,
            feature=feature,
            output=output,
            params=params,
        )

    if _is_numeric_feature(context, feature):
        return regressing_numeric.real_predictions(context=context, feature=feature, params=params)
    return regressing_categorical.real_predictions(context=context, feature=feature, params=params)


def individual_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return individual prediction plotter for the selected context and feature kind."""
    if is_classification_context(context):
        if _is_numeric_feature(context, feature):
            return classifying_numeric.individual_predictions(
                context=context,
                feature=feature,
                output=output,
                locality_technique=locality_technique,
                params=params,
            )
        return classifying_categorical.individual_predictions(
            context=context,
            feature=feature,
            output=output,
            locality_technique=locality_technique,
            params=params,
        )

    if _is_numeric_feature(context, feature):
        return regressing_numeric.individual_explanations(
            context=context,
            feature=feature,
            locality_technique=locality_technique,
            params=params,
        )
    return regressing_categorical.individual_predictions(
        context=context,
        feature=feature,
        locality_technique=locality_technique,
        params=params,
    )


def averaging_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    marginal_bins_as_lines: bool = False,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return averaging prediction plotter for the selected context and feature kind."""
    if is_classification_context(context):
        if _is_numeric_feature(context, feature):
            return classifying_numeric.averaging_predictions(
                context=context,
                feature=feature,
                output=output,
                locality_technique=locality_technique,
                marginal_bins_as_lines=marginal_bins_as_lines,
                params=params,
            )
        return classifying_categorical.averaging_predictions(
            context=context,
            feature=feature,
            output=output,
            locality_technique=locality_technique,
            params=params,
        )

    if _is_numeric_feature(context, feature):
        return regressing_numeric.averaging_explanation(
            context=context,
            feature=feature,
            locality_technique=locality_technique,
            marginal_bins_as_lines=marginal_bins_as_lines,
            params=params,
        )
    return regressing_categorical.averaging_explanation(
        context=context,
        feature=feature,
        locality_technique=locality_technique,
        params=params,
    )


def real_predictions_stacked(
    context: ExplanationContext,
    feature: str,
    *,
    bins: int | None = None,
    colors_by_output: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return stacked real-prediction plotter for classification contexts."""
    if not is_classification_context(context):
        raise ValueError("real_predictions_stacked is only supported for classification contexts.")

    if _is_numeric_feature(context, feature):
        return classifying_numeric.real_predictions_stacked(
            context=context,
            feature=feature,
            bins=bins,
            colors_by_output=colors_by_output,
            params=params,
        )

    return classifying_categorical.real_predictions_stacked(
        context=context,
        feature=feature,
        colors_by_output=colors_by_output,
        params=params,
    )


def real_predictions_overlap(
    context: ExplanationContext,
    feature: str,
    *,
    bins: int | None = None,
    colors_by_output: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return overlap real-prediction plotter for classification numeric features."""
    if not is_classification_context(context) or not _is_numeric_feature(context, feature):
        raise ValueError("real_predictions_overlap is only supported for classification numeric features.")

    return classifying_numeric.real_predictions_overlap(
        context=context,
        feature=feature,
        bins=bins,
        colors_by_output=colors_by_output,
        params=params,
    )


def averaging_explanation(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    grade: int = 0,
    marginal_bins_as_lines: bool = False,
    colors_by_output: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return explanation-oriented averaging plotter for the selected context/feature kind."""
    if is_classification_context(context):
        if _is_numeric_feature(context, feature):
            return classifying_numeric.averaging_explanation(
                context=context,
                feature=feature,
                locality_technique=locality_technique,
                grade=grade,
                colors_by_output=colors_by_output,
                params=params,
            )
        return classifying_categorical.averaging_explanation(
            context=context,
            feature=feature,
            locality_technique=locality_technique,
            colors_by_output=colors_by_output,
            params=params,
        )

    if _is_numeric_feature(context, feature):
        return regressing_numeric.averaging_explanation(
            context=context,
            feature=feature,
            grade=grade,
            locality_technique=locality_technique,
            marginal_bins_as_lines=marginal_bins_as_lines,
            params=params,
        )

    return regressing_categorical.averaging_explanation(
        context=context,
        feature=feature,
        locality_technique=locality_technique,
        params=params,
    )


__all__ = [
    "averaging_explanation",
    "averaging_predictions",
    "distribution",
    "feature_values",
    "histogram",
    "individual_predictions",
    "locality_accumulation",
    "real_predictions",
    "real_predictions_overlap",
    "real_predictions_stacked",
]
