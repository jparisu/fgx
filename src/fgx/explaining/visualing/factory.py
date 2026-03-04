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
from fgx.visualizing.dataplotting import DataPlotter, DataPlotter3D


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


def prediction_distributions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    grade: int = 0,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return one vertical prediction-distribution profile per study-feature value."""
    if is_classification_context(context):
        if _is_numeric_feature(context, feature):
            return classifying_numeric.prediction_distributions(
                context=context,
                feature=feature,
                output=output,
                locality_technique=locality_technique,
                grade=grade,
                params=params,
            )
        return classifying_categorical.prediction_distributions(
            context=context,
            feature=feature,
            output=output,
            locality_technique=locality_technique,
            grade=grade,
            params=params,
        )

    if _is_numeric_feature(context, feature):
        return regressing_numeric.prediction_distributions(
            context=context,
            feature=feature,
            locality_technique=locality_technique,
            grade=grade,
            params=params,
        )
    return regressing_categorical.prediction_distributions(
        context=context,
        feature=feature,
        locality_technique=locality_technique,
        params=params,
    )


def prediction_distributions_3d(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    grade: int = 0,
    theme: str = "cool",
    density_points: int = 140,
    azimuth: float = 45.0,
    elevation: float = 25.0,
    show_average_prediction: bool = True,
    show_real_predictions: bool = True,
    curve_params: Mapping[str, Any] | None = None,
    area_params: Mapping[str, Any] | None = None,
    average_params: Mapping[str, Any] | None = None,
    real_params: Mapping[str, Any] | None = None,
) -> DataPlotter3D:
    """Return a 3D prediction-distribution plotter for regression numeric features."""
    if is_classification_context(context):
        raise ValueError("prediction_distributions_3d is only supported for regression contexts.")
    if not _is_numeric_feature(context, feature):
        raise ValueError("prediction_distributions_3d is only supported for numeric features.")

    return regressing_numeric.prediction_distributions_3d(
        context=context,
        feature=feature,
        locality_technique=locality_technique,
        grade=grade,
        theme=theme,
        density_points=density_points,
        azimuth=azimuth,
        elevation=elevation,
        show_average_prediction=show_average_prediction,
        show_real_predictions=show_real_predictions,
        curve_params=curve_params,
        area_params=area_params,
        average_params=average_params,
        real_params=real_params,
    )


def prediction_sigma_bands(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    grade: int = 0,
    n_areas: int = 3,
    sigma_step: float = 1.0,
    opacity_start: float = 0.45,
    opacity_decay: float = 0.65,
    min_opacity: float = 0.05,
    params: Mapping[str, Any] | None = None,
    plot_boundary_lines: bool = False,
    boundary_line_params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return multi-sigma bands from per-x weighted prediction distributions."""
    if is_classification_context(context):
        raise ValueError("prediction_sigma_bands is only supported for regression contexts.")
    if not _is_numeric_feature(context, feature):
        raise ValueError("prediction_sigma_bands is only supported for numeric features.")

    return regressing_numeric.prediction_sigma_bands(
        context=context,
        feature=feature,
        locality_technique=locality_technique,
        grade=grade,
        n_areas=n_areas,
        sigma_step=sigma_step,
        opacity_start=opacity_start,
        opacity_decay=opacity_decay,
        min_opacity=min_opacity,
        params=params,
        plot_boundary_lines=plot_boundary_lines,
        boundary_line_params=boundary_line_params,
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
    "prediction_distributions_3d",
    "prediction_sigma_bands",
    "real_predictions",
    "real_predictions_overlap",
    "real_predictions_stacked",
]
