"""Reusable context and feature validators for visualization helpers."""

from __future__ import annotations

from fgx.explaining.visualing.types import ExplanationContext


def is_classification_context(context: ExplanationContext) -> bool:
    """Return whether a context is backed by classification base configuration."""
    return callable(getattr(context.get_configuration().base, "classes", None))


def ensure_regression_context(context: ExplanationContext) -> None:
    """Validate that the context is regression-oriented."""
    if is_classification_context(context):
        raise ValueError("This visualization API only supports regression contexts.")


def ensure_classification_context(context: ExplanationContext) -> None:
    """Validate that the context is classification-oriented."""
    if not is_classification_context(context):
        raise ValueError("This visualization API only supports classification contexts.")


def ensure_numeric_feature(context: ExplanationContext, feature: str) -> None:
    """Validate that the selected feature is numeric."""
    if context.study_feature_configuration(feature).is_categorical():
        raise ValueError(f"Feature '{feature}' is categorical, numeric feature required.")


def ensure_categorical_feature(context: ExplanationContext, feature: str) -> None:
    """Validate that the selected feature is categorical."""
    if context.study_feature_configuration(feature).is_numeric():
        raise ValueError(f"Feature '{feature}' is numeric, categorical feature required.")


def ensure_single_feature_context(context: ExplanationContext, feature: str) -> None:
    """Validate one-feature context and ensure ``feature`` is configured."""
    configuration = context.get_configuration()
    if configuration.features_to_study_length() != 1:
        raise ValueError(
            "2D feature visualizations require exactly one configured study feature; "
            f"found {configuration.features_to_study_length()}."
        )

    configured = configuration.features_to_study()
    if feature not in configured:
        raise KeyError(f"Feature '{feature}' is not configured as study feature. Known features: {configured}.")
