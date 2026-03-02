"""Shared validation helpers for visual explanation functions."""

from fgx.explaining.visualing.basing.context_checks import (
    ensure_categorical_feature,
    ensure_classification_context,
    ensure_numeric_feature,
    ensure_regression_context,
    ensure_single_feature_context,
    is_classification_context,
)

__all__ = [
    "ensure_categorical_feature",
    "ensure_classification_context",
    "ensure_numeric_feature",
    "ensure_regression_context",
    "ensure_single_feature_context",
    "is_classification_context",
]
