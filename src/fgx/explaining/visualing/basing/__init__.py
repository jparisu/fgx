"""Base classes and validation helpers for visual explanation techniques."""

from fgx.explaining.visualing.basing.BaseFeatureVisualizationTechnique import BaseFeatureVisualizationTechnique
from fgx.explaining.visualing.basing.context_checks import (
    ensure_categorical_feature,
    ensure_classification_context,
    ensure_numeric_feature,
    ensure_regression_context,
    is_classification_context,
)
from fgx.explaining.visualing.basing.PredictionFeatureVisualizationTechnique import (
    PredictionFeatureVisualizationTechnique,
)

__all__ = [
    "BaseFeatureVisualizationTechnique",
    "PredictionFeatureVisualizationTechnique",
    "ensure_categorical_feature",
    "ensure_classification_context",
    "ensure_numeric_feature",
    "ensure_regression_context",
    "is_classification_context",
]
