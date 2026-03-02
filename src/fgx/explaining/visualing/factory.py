"""Dispatcher helpers that select regression/classification visualization submodules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fgx.explaining.visualing.basing import is_classification_context
from fgx.explaining.visualing.classifying import categorical as classifying_categorical
from fgx.explaining.visualing.classifying import numeric as classifying_numeric
from fgx.explaining.visualing.regressing import categorical as regressing_categorical
from fgx.explaining.visualing.regressing import numeric as regressing_numeric
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting import DataPlotter


def _is_numeric_feature(context: ExplanationContext, feature: str) -> bool:
    return context.study_feature_configuration(feature).is_numeric()


def histogram(
    context: ExplanationContext,
    feature: str,
    *,
    bins: int | None = None,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return histogram plotter for the selected context/feature kind."""
    if is_classification_context(context):
        if _is_numeric_feature(context, feature):
            return classifying_numeric.histogram(context=context, feature=feature, bins=bins, params=params)
        return classifying_categorical.histogram(context=context, feature=feature, bins=bins, params=params)

    if _is_numeric_feature(context, feature):
        return regressing_numeric.histogram(context=context, feature=feature, bins=bins, params=params)
    return regressing_categorical.histogram(context=context, feature=feature, bins=bins, params=params)


def real_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return real-prediction scatter plotter for the selected context/feature kind."""
    if is_classification_context(context):
        if _is_numeric_feature(context, feature):
            return classifying_numeric.real_predictions(context=context, feature=feature, output=output, params=params)
        return classifying_categorical.real_predictions(context=context, feature=feature, output=output, params=params)

    if _is_numeric_feature(context, feature):
        return regressing_numeric.real_predictions(context=context, feature=feature, params=params)
    return regressing_categorical.real_predictions(context=context, feature=feature, params=params)


def distribution(
    context: ExplanationContext,
    feature: str,
    *,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return y=0 distribution scatter plotter for the selected context/feature kind."""
    if is_classification_context(context):
        if _is_numeric_feature(context, feature):
            return classifying_numeric.distribution(context=context, feature=feature, params=params)
        return classifying_categorical.distribution(context=context, feature=feature, params=params)

    if _is_numeric_feature(context, feature):
        return regressing_numeric.distribution(context=context, feature=feature, params=params)
    return regressing_categorical.distribution(context=context, feature=feature, params=params)


def individual_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return individual prediction lines for the selected context/feature kind."""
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
        return regressing_numeric.individual_predictions(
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
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return weighted-average prediction plotter for the selected context/feature kind."""
    if is_classification_context(context):
        if _is_numeric_feature(context, feature):
            return classifying_numeric.averaging_predictions(
                context=context,
                feature=feature,
                output=output,
                locality_technique=locality_technique,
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
        return regressing_numeric.averaging_predictions(
            context=context,
            feature=feature,
            locality_technique=locality_technique,
            params=params,
        )
    return regressing_categorical.averaging_predictions(
        context=context,
        feature=feature,
        locality_technique=locality_technique,
        params=params,
    )


__all__ = [
    "averaging_predictions",
    "distribution",
    "histogram",
    "individual_predictions",
    "real_predictions",
]
