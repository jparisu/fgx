"""Classification + categorical feature visualization functions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fgx.explaining.visualing.basing import ensure_categorical_feature, ensure_classification_context
from fgx.explaining.visualing.techniques import (
    AveragingPredictionsVisualization,
    DistributionVisualization,
    HistogramVisualization,
    IndividualPredictionsVisualization,
    RealPredictionsVisualization,
)
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting import DataPlotter


def histogram(
    context: ExplanationContext,
    feature: str,
    *,
    bins: int | None = None,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return feature histogram plotter for a classification categorical feature."""
    ensure_classification_context(context)
    ensure_categorical_feature(context, feature)
    return HistogramVisualization(context=context, feature=feature, bins=bins, params=params).build()


def real_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return real-prediction scatter plotter for a classification categorical feature."""
    ensure_classification_context(context)
    ensure_categorical_feature(context, feature)
    return RealPredictionsVisualization(context=context, feature=feature, output=output, params=params).build()


def distribution(
    context: ExplanationContext,
    feature: str,
    *,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return distribution scatter plotter for a classification categorical feature."""
    ensure_classification_context(context)
    ensure_categorical_feature(context, feature)
    return DistributionVisualization(context=context, feature=feature, params=params).build()


def individual_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return individual-prediction lines for a classification categorical feature."""
    ensure_classification_context(context)
    ensure_categorical_feature(context, feature)
    return IndividualPredictionsVisualization(
        context=context,
        feature=feature,
        output=output,
        locality_technique=locality_technique,
        params=params,
    ).build()


def averaging_predictions(
    context: ExplanationContext,
    feature: str,
    *,
    output: str | int | None = None,
    locality_technique: str = "uniform",
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return weighted-average prediction plotter for a classification categorical feature."""
    ensure_classification_context(context)
    ensure_categorical_feature(context, feature)
    return AveragingPredictionsVisualization(
        context=context,
        feature=feature,
        output=output,
        locality_technique=locality_technique,
        params=params,
    ).build()


__all__ = [
    "averaging_predictions",
    "distribution",
    "histogram",
    "individual_predictions",
    "real_predictions",
]
