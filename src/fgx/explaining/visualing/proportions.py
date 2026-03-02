"""Proportion-focused 2D visual explanation functions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.explaining.visualing.basing import ensure_single_feature_context
from fgx.explaining.visualing.common import (
    encode_categories,
    grid_feature_values,
    histogram_bins,
    merge_params,
    normalize_zero_one,
    real_feature_values,
    total_locality_curve,
)
from fgx.explaining.visualing.types import ExplanationContext
from fgx.visualizing.dataplotting import DataPlotter
from fgx.visualizing.dataplotting.d2.derivating import (
    LineWithBelowArea_DP2,
    VerticalLine_DP2,
    WeightedStackHistogram_DP2,
)
from fgx.visualizing.dataplotting.d2.primitiving import Scatter_DP2
from fgx.visualizing.dataplotting.primitiving import DP_Collection


def histogram(
    context: ExplanationContext,
    feature: str,
    *,
    bins: int | None = None,
    params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return a histogram of real dataset feature values."""
    ensure_single_feature_context(context, feature)

    values = real_feature_values(context, feature)
    if context.study_feature_configuration(feature).is_numeric():
        histogram_values = np.asarray(values, dtype=float)
    else:
        histogram_values = encode_categories(values=values, categories=grid_feature_values(context, feature))

    resolved_bins = histogram_bins(context=context, feature=feature, bins=bins)
    counts, _ = np.histogram(histogram_values, bins=resolved_bins)
    max_count = float(np.max(counts)) if counts.size > 0 else 0.0
    weight_scale = 1.0 if max_count <= 0.0 else 1.0 / max_count

    merged_params = merge_params(
        {
            "bins": resolved_bins,
            "alpha": 0.35,
            "density": False,
            "label": "histogram",
        },
        params,
    )

    return WeightedStackHistogram_DP2(
        values=[histogram_values],
        weights=[np.full(histogram_values.shape[0], weight_scale, dtype=float)],
        params=merged_params,
    )


def distribution(
    context: ExplanationContext,
    feature: str,
    *,
    y: float = 0.1,
    params: Mapping[str, Any] | None = None,
) -> Scatter_DP2:
    """Return a near-axis scatter distribution of real dataset feature values."""
    ensure_single_feature_context(context, feature)

    x_values = real_feature_values(context, feature)
    y_values = np.full(x_values.shape[0], float(y), dtype=float)

    merged_params = merge_params(
        {
            "alpha": 0.35,
            "marker": "line-ns",
            "markersize": 3.0,
            "label": "distribution",
        },
        params,
    )
    return Scatter_DP2(x=x_values, y=y_values, params=merged_params)


def feature_values(
    context: ExplanationContext,
    feature: str,
    *,
    y_min: float = 0.0,
    y_max: float = 1.0,
    params: Mapping[str, Any] | None = None,
) -> DP_Collection:
    """Return dashed vertical lines at each configured study-feature value."""
    ensure_single_feature_context(context, feature)

    grid_values = grid_feature_values(context, feature)
    if context.study_feature_configuration(feature).is_numeric():
        x_values = np.asarray(grid_values, dtype=float)
    else:
        x_values = encode_categories(values=grid_values, categories=grid_values)

    line_params = merge_params(
        {
            "linestyle": "dashed",
            "linewidth": 1.0,
            "alpha": 0.6,
            "color": "gray",
            "label": "feature values",
        },
        params,
    )

    collection = DP_Collection(single_label=True)
    for x_value in x_values:
        collection.add(VerticalLine_DP2(x=float(x_value), y_min=float(y_min), y_max=float(y_max), params=line_params))
    return collection


def locality_accumulation(
    context: ExplanationContext,
    feature: str,
    *,
    locality_technique: str = "uniform",
    normalize: bool = True,
    line_params: Mapping[str, Any] | None = None,
    area_params: Mapping[str, Any] | None = None,
) -> DataPlotter:
    """Return normalized accumulated locality weights over feature grid values."""
    ensure_single_feature_context(context, feature)

    x_values = grid_feature_values(context, feature)
    if context.study_feature_configuration(feature).is_numeric():
        x_axis = np.asarray(x_values, dtype=float)
    else:
        x_axis = encode_categories(values=x_values, categories=x_values)

    total_weights = total_locality_curve(context=context, locality_technique=locality_technique)
    y_values = normalize_zero_one(total_weights) if normalize else np.asarray(total_weights, dtype=float)

    merged_line = merge_params(
        {
            "color": "green",
            "linewidth": 2.0,
            "label": "locality accumulation",
        },
        line_params,
    )
    merged_area = merge_params(
        {
            "color": "green",
            "fill_alpha": 0.2,
            "label": "locality accumulation",
        },
        area_params,
    )

    return LineWithBelowArea_DP2(x=x_axis, y=y_values, line_params=merged_line, area_params=merged_area)


__all__ = [
    "distribution",
    "feature_values",
    "histogram",
    "locality_accumulation",
]
