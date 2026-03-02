"""Shared helpers for 2D visual explanation builders."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.coring.FGXplanation import FGXplanation
from fgx.explaining.visualing.basing import ensure_single_feature_context
from fgx.explaining.visualing.types import ExplanationContext
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes

DEFAULT_COLOR_CYCLE = [
    "blue",
    "red",
    "green",
    "orange",
    "purple",
    "cyan",
    "magenta",
    "yellow",
    "black",
    "gray",
    "pink",
    "brown",
]


def merge_params(defaults: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return merged plotting params where user values override defaults."""
    merged = dict(defaults)
    if overrides:
        merged.update(dict(overrides))
    return merged


def resolve_output(context: ExplanationContext, output: str | int | None) -> tuple[int, str]:
    """Resolve output selector into ``(index, name)``."""
    output_names = context.output_names()

    if output is None:
        return 0, output_names[0]

    if isinstance(output, int):
        if output < 0 or output >= len(output_names):
            raise IndexError(f"Output index {output} is out of bounds for {len(output_names)} outputs.")
        return output, output_names[output]

    output_name = str(output)
    if output_name not in output_names:
        raise KeyError(f"Output '{output_name}' not found. Known outputs: {output_names}.")
    return output_names.index(output_name), output_name


def real_feature_values(context: ExplanationContext, feature: str) -> np.ndarray:
    """Return study-feature values from the real dataset."""
    ensure_single_feature_context(context, feature)
    return np.asarray(context.study_feature_values(feature=feature, source="data"))


def grid_feature_values(context: ExplanationContext, feature: str) -> np.ndarray:
    """Return configured study-feature grid values."""
    ensure_single_feature_context(context, feature)
    return np.asarray(context.study_feature_values(feature=feature, source="grid"))


def encode_categories(values: np.ndarray, categories: np.ndarray) -> np.ndarray:
    """Encode category labels into index positions based on configured order."""
    mapping = {value: float(idx) for idx, value in enumerate(np.asarray(categories).tolist())}

    encoded: list[float] = []
    for value in np.asarray(values).tolist():
        if value not in mapping:
            mapping[value] = float(len(mapping))
        encoded.append(mapping[value])
    return np.asarray(encoded, dtype=float)


def histogram_bins(context: ExplanationContext, feature: str, bins: int | None) -> int:
    """Resolve histogram bins from explicit value or context defaults."""
    if bins is not None:
        return int(bins)

    marginal_bins = context.marginal_bin_count(feature=feature)
    if marginal_bins is not None:
        return int(marginal_bins)

    feature_values = grid_feature_values(context, feature)
    if context.study_feature_configuration(feature).is_categorical():
        return int(max(1, feature_values.shape[0]))

    return 30


def prediction_explanation(
    context: ExplanationContext,
    locality_technique: str,
    grade: int,
) -> FGXplanation:
    """Return locality-aware prediction explanation for ``grade``."""
    return context.predictions(locality_technique=locality_technique, grade=grade)


def output_stacked_prediction(
    context: ExplanationContext,
    *,
    output: str | int | None,
    locality_technique: str,
    grade: int,
) -> tuple[StackedHyperPlanes, StackedHyperPlanes, str]:
    """Return selected output predictions and aligned locality weights."""
    explanation = prediction_explanation(context=context, locality_technique=locality_technique, grade=grade)
    _, output_name = resolve_output(context, output)

    stacked_predictions = explanation.get_output(output=output_name)
    locality_weights = explanation.get_locality_weights()
    if locality_weights is None:
        locality_weights = context.locality_weights(locality_technique)

    return stacked_predictions, locality_weights, output_name


def output_real_predictions(context: ExplanationContext, output: str | int | None = None) -> tuple[np.ndarray, str]:
    """Return real-dataset predictions for the selected output."""
    output_idx, output_name = resolve_output(context, output)
    predictions = context.get_configuration().base.get_real_predictions()
    return np.asarray(predictions[output_idx], dtype=float), output_name


def stacked_targets_matrix(stacked: StackedHyperPlanes) -> np.ndarray:
    """Convert stacked hyperplanes into a ``(n_samples, n_points)`` matrix."""
    rows = [np.asarray(target, dtype=float).reshape(-1) for target in stacked.targets]
    return np.asarray(rows, dtype=float)


def weighted_average(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return weighted average along axis 0 with zero-safe normalization."""
    numerator = np.sum(values * weights, axis=0)
    denominator = np.sum(weights, axis=0)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0,
    )


def weighted_sum(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return weighted sum along axis 0."""
    return np.sum(values * weights, axis=0)


def accumulated_weights(weights: np.ndarray) -> np.ndarray:
    """Return accumulated weights along samples for each grid point."""
    return np.sum(np.asarray(weights, dtype=float), axis=0)


def is_binary_partition_weights(weights: np.ndarray, atol: float = 1e-10) -> bool:
    """Return whether weights behave as a binary partition over sorted grid points."""
    arr = np.asarray(weights, dtype=float)
    if arr.ndim != 2:
        return False

    is_zero_or_one = np.isclose(arr, 0.0, atol=atol) | np.isclose(arr, 1.0, atol=atol)
    if not bool(np.all(is_zero_or_one)):
        return False

    row_membership = np.sum(np.isclose(arr, 1.0, atol=atol), axis=1)
    if not bool(np.all(row_membership >= 1)):
        return False

    # Marginal-like partitions have one contiguous active region per sample.
    for row in arr:
        active_indices = np.flatnonzero(np.isclose(row, 1.0, atol=atol))
        if active_indices.size == 0:
            return False
        if active_indices[-1] - active_indices[0] + 1 != active_indices.size:
            return False

    return True


def partition_average_segments(values: np.ndarray, weights: np.ndarray, x_values: np.ndarray) -> list[np.ndarray]:
    """Return disconnected averaged line segments grouped by partition columns."""
    value_matrix = np.asarray(values, dtype=float)
    weight_matrix = np.asarray(weights, dtype=float)
    x_axis = np.asarray(x_values, dtype=float).reshape(-1)
    if value_matrix.shape != weight_matrix.shape:
        raise ValueError(
            "partition_average_segments expects matching value/weight shapes; "
            f"got {value_matrix.shape} and {weight_matrix.shape}."
        )
    if value_matrix.shape[1] != x_axis.shape[0]:
        raise ValueError(
            "partition_average_segments expects x_values length to match value columns; "
            f"got {x_axis.shape[0]} and {value_matrix.shape[1]}."
        )

    groups: list[np.ndarray] = []
    start = 0
    for idx in range(1, weight_matrix.shape[1]):
        if not np.allclose(weight_matrix[:, idx], weight_matrix[:, start]):
            groups.append(np.arange(start, idx, dtype=int))
            start = idx
    groups.append(np.arange(start, weight_matrix.shape[1], dtype=int))

    segments: list[np.ndarray] = []
    for group in groups:
        sample_weights = weight_matrix[:, int(group[0])]
        denominator = float(np.sum(sample_weights))
        if denominator <= 0.0:
            continue
        y_segment = np.sum(value_matrix[:, group] * sample_weights[:, None], axis=0) / denominator
        x_segment = x_axis[group]

        # LineSet requires at least two points per segment.
        if x_segment.size == 1:
            x_segment = np.asarray([x_segment[0], x_segment[0]], dtype=float)
            y_segment = np.asarray([y_segment[0], y_segment[0]], dtype=float)
        segments.append(np.column_stack((x_segment, y_segment)))

    return segments


def partition_average_lines(values: np.ndarray, weights: np.ndarray) -> list[np.ndarray]:
    """Return one averaged line per partition column in a weight matrix."""
    value_matrix = np.asarray(values, dtype=float)
    weight_matrix = np.asarray(weights, dtype=float)
    if value_matrix.shape != weight_matrix.shape:
        raise ValueError(
            "partition_average_lines expects matching value/weight shapes; "
            f"got {value_matrix.shape} and {weight_matrix.shape}."
        )

    lines: list[np.ndarray] = []
    for idx in range(weight_matrix.shape[1]):
        sample_weights = weight_matrix[:, idx]
        denominator = float(np.sum(sample_weights))
        if denominator <= 0.0:
            continue
        numerator = np.sum(value_matrix * sample_weights[:, None], axis=0)
        lines.append(numerator / denominator)

    return lines


def normalize_zero_one(values: np.ndarray) -> np.ndarray:
    """Normalize values into ``[0, 1]`` with stable degenerate handling."""
    arr = np.asarray(values, dtype=float)
    min_value = float(np.min(arr))
    max_value = float(np.max(arr))
    if np.isclose(max_value, min_value):
        if np.isclose(max_value, 0.0):
            return np.zeros_like(arr, dtype=float)
        return np.ones_like(arr, dtype=float)
    return (arr - min_value) / (max_value - min_value)


def total_locality_curve(context: ExplanationContext, locality_technique: str) -> np.ndarray:
    """Return sample-summed locality weights over the study grid."""
    stacked_weights = context.locality_weights(locality_technique=locality_technique)
    weights_matrix = stacked_targets_matrix(stacked_weights)
    return np.sum(weights_matrix, axis=0)


def layer_colors(output_names: list[str], colors_by_output: Mapping[str, str] | None) -> list[str]:
    """Resolve one color token per output layer."""
    colors: list[str] = []
    for idx, output_name in enumerate(output_names):
        if colors_by_output is not None and output_name in colors_by_output:
            colors.append(colors_by_output[output_name])
            continue
        colors.append(DEFAULT_COLOR_CYCLE[idx % len(DEFAULT_COLOR_CYCLE)])
    return colors


def ensure_non_empty_series(values: np.ndarray) -> np.ndarray:
    """Return an array suitable for box plotting, preserving empty categories."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        return np.asarray([np.nan], dtype=float)
    return arr
