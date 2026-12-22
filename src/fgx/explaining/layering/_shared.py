"""Package-private helpers of :mod:`fgx.explaining.layering`.

They read what a layer draws from an explanation context (its summaries and
its per-instance data) and hold the default palette of the standard
localities.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.coring.configuring.basing import ClassificationBaseConfiguration
from fgx.explaining._shared import (
    base_dataframe,
    categories,
    category_positions,
    class_key,
    class_names,
    feature_column,
    feature_kind,
    study_feature,
)
from fgx.explaining.summarizing import ExplanationSummary1D, FeatureKind
from fgx.mathing.localiting import Locality
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.visualizing import Color, Scatter, ScatterParameter
from fgx.visualizing.elementing.paneling import Panel

TWO_CLASSES_NEEDED = (
    "needs a classifier with at least two classes "
    "(one probability column per class, e.g. predict_proba)"
)
"""End of the error message of a layer drawn on a model with fewer than two classes."""


def check_classifier(layer_name: str, context: ExplanationContext) -> None:
    """Raise an error when the model of ``context`` cannot be a classifier.

    A classification configuration passes: its classes may be known only after
    the model runs, so the layer checks their number when it draws. Any other
    configuration must name two classes or more without running the model.

    Args:
        layer_name: Name of the layer, for the message.
        context: An explanation context.

    Raises:
        ValueError: If the model has a single output (a regression).
    """
    base = context.configuration.base_configuration
    if isinstance(base, ClassificationBaseConfiguration):
        return
    if len(base.classes()) < 2:
        raise ValueError(f"{layer_name} {TWO_CLASSES_NEEDED}, but the model is a regression")


_PALETTES: dict[str, tuple[str, str]] = {
    "uniform": ("lightblue", "navy"),
    "marginal": ("burlywood", "saddlebrown"),
    "kernel": ("mediumseagreen", "darkgreen"),
}
"""``(light, dark)`` colors of the standard localities: PDP blue, m-PDP brown, l-PDP green."""

_NEUTRAL_PALETTE = ("lightgrey", "dimgrey")
"""``(light, dark)`` colors of any other locality."""


@dataclass(frozen=True)
class RawData:
    """Per-instance data of an explanation context, for the layers.

    Attributes:
        x: Study-feature value of every instance (its category position for a
            categorical feature, NaN for a value that is not a category).
        y: Model response of every instance (the selected class probability for
            classification).
        classes: Predicted (argmax) class of every instance, or ``None`` for
            regression.
        feature: Original study-feature values, or ``None`` for regression.
        probabilities: Predicted probability of every class, keyed by class
            name, or ``None`` for regression.
    """

    x: np.ndarray
    y: np.ndarray
    classes: np.ndarray | None = None
    feature: np.ndarray | None = None
    probabilities: dict[str, np.ndarray] | None = None


def palette(locality: str | None) -> tuple[str, str]:
    """Return the ``(light, dark)`` colors of a locality.

    Args:
        locality: A locality name.

    Returns:
        The colors of ``"uniform"``, ``"marginal"`` and ``"kernel"``, and
        neutral greys for any other name.
    """
    return _PALETTES.get(locality or "", _NEUTRAL_PALETTE)


def explanation_summary(
    context: ExplanationContext, locality: str, class_selector: str | int | None = None
) -> ExplanationSummary1D:
    """Return the summary of the explanation of one locality and class.

    Args:
        context: An explanation context studying one feature.
        locality: Name of a locality of the context.
        class_selector: Class of a classifier (by default the second of two
            classes, the first otherwise).

    Returns:
        The one-feature summary of ``context.generate(locality)``.

    Raises:
        KeyError: If the context has no locality of that name.
    """
    return ExplanationSummary1D(
        context.generate(locality), class_selector, feature_kind=feature_kind(context)
    )


def raw_data(context: ExplanationContext, class_selector: str | int | None = None) -> RawData:
    """Return the per-instance data of an explanation context.

    The predictions come from the base configuration's cached
    :meth:`BaseConfiguration.real_predictions`, so the model runs on the
    reference dataset at most once.

    Args:
        context: An explanation context studying one feature.
        class_selector: Class whose probability is ``y`` (by default the
            second of two classes, the first otherwise).

    Returns:
        The feature value and model response of every instance, plus the
        predicted classes and the class probabilities of a classifier.
    """
    column = feature_column(base_dataframe(context), study_feature(context)).to_numpy()
    if feature_kind(context) is FeatureKind.CATEGORICAL:
        raw_x = category_positions(column, categories(context))
    else:
        raw_x = np.asarray(column, dtype=float)
    predictions = context.configuration.base_configuration.real_predictions()
    selected = class_key(list(predictions), class_selector)
    raw_y = np.asarray(predictions[selected], dtype=float)
    classes = class_names(context)
    if not classes:
        return RawData(raw_x, raw_y)
    probabilities = {name: np.asarray(predictions[name], dtype=float) for name in classes}
    matrix = np.column_stack([probabilities[name] for name in classes])
    predicted = np.asarray(classes)[np.argmax(matrix, axis=1)]
    return RawData(raw_x, raw_y, predicted, column, probabilities)


def kernel_locality(context: ExplanationContext, locality: str) -> Locality | None:
    """Return a locality of a context by name, or ``None`` when it has none of that name.

    Args:
        context: An explanation context.
        locality: The locality name.

    Returns:
        The locality.
    """
    configuration = context.configuration.locality_configurations.get(locality)
    return None if configuration is None else configuration.locality


def marginal_spans(context: ExplanationContext, locality: str, x: np.ndarray) -> np.ndarray | None:
    """Return the bin ``(start, end)`` of each drawn x value under a marginal locality.

    Args:
        context: An explanation context studying one feature.
        locality: The locality name.
        x: The drawn positions of the feature values (:func:`feature_positions`).

    Returns:
        A ``(len(x), 2)`` array of bin edges, or ``None`` when the locality is
        not a one-dimensional
        :class:`~fgx.mathing.localiting.marginalizing.MarginalLocality`.
    """
    marginal = kernel_locality(context, locality)
    if not isinstance(marginal, MarginalLocality) or marginal.dimension != 1:
        return None
    edges = marginal.bin_limits[0]
    bins = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, edges.size - 2)
    return np.column_stack([edges[bins], edges[bins + 1]])


def class_colors(palette_name: str, count: int) -> list[Color]:
    """Return one color per class from a matplotlib palette.

    Args:
        palette_name: A matplotlib colormap name, e.g. ``"tab10"``.
        count: Number of classes.

    Returns:
        The colors, in class order.
    """
    return [Color.from_palette(palette_name, index, max(count, 2)) for index in range(count)]


def as_list(values: Any) -> list[float]:
    """Return a plain list of floats from an array-like."""
    return [float(value) for value in np.asarray(values, dtype=float)]


def feature_positions(summary: ExplanationSummary1D) -> np.ndarray:
    """Return the x positions at which a summary's study-feature values are drawn.

    Args:
        summary: The explanation summary of one cell.

    Returns:
        The feature values as floats for a numerical feature, and the category
        positions ``0 .. gamma - 1`` for a categorical one.
    """
    values = summary.feature_values()
    if summary.feature_kind() is FeatureKind.CATEGORICAL:
        return np.arange(len(values), dtype=float)
    return np.asarray(values, dtype=float)


def grouped_class_probabilities(
    raw_feature: np.ndarray,
    raw_probabilities: dict[str, np.ndarray],
    classes: Sequence[Any],
    order: Sequence[Any],
) -> tuple[list[str], list[list[list[float]]]]:
    """Group per-class predicted probabilities by categorical-feature value.

    Args:
        raw_feature: The categorical feature value of every instance.
        raw_probabilities: Predicted probability of every class, keyed by class.
        classes: Class names, in drawing order.
        order: Ordered categories; values that are not a category are left
            out.

    Returns:
        The category labels and a ``data[category][class]`` matrix of the
        probability samples, ready for a ``GroupedDistribution``.
    """
    positions = category_positions(raw_feature, order)
    data = [
        [raw_probabilities[name][positions == index].tolist() for name in classes]
        for index in range(len(order))
    ]
    return [str(category) for category in order], data


def bin_segments(
    summary: ExplanationSummary1D,
    spans: np.ndarray | None = None,
) -> list[tuple[list[float], list[float]]]:
    """Split a marginal mean curve into one full segment per bin.

    A marginal mean is piecewise: within a bin the contributing instances are
    constant, and the set changes at each bin edge. Points are grouped into bins
    by that active-instance set; each bin keeps all of its points (so a segment
    spans exactly its bin, matching the m-ICE extent) and segments are returned
    separately so they render disconnected. With ``spans`` (the bin of each
    point, see :func:`marginal_spans`), a bin holding a single point is drawn
    flat across that bin.
    """
    x = feature_positions(summary)
    y = np.asarray(summary.pdp_curve().y, dtype=float)
    weights = np.asarray(summary.ice_curves().weights, dtype=float)
    if weights.ndim != 2 or weights.shape[1] != len(x):
        return [([float(v) for v in x], [float(v) for v in y])]
    active = weights >= 0.5

    def segment(start: int, stop: int) -> tuple[list[float], list[float]]:
        if spans is not None and stop - start == 1:
            return [float(v) for v in spans[start]], [float(y[start])] * 2
        return [float(v) for v in x[start:stop]], [float(v) for v in y[start:stop]]

    segments: list[tuple[list[float], list[float]]] = []
    start = 0
    for index in range(1, len(x)):
        if bool(np.any(active[:, index] != active[:, index - 1])):
            segments.append(segment(start, index))
            start = index
    segments.append(segment(start, len(x)))
    return segments


def single_point_segments(
    segments: list[tuple[list[float], list[float]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinates of the segments made of a single point.

    Args:
        segments: ``(x, y)`` segments, e.g. from :func:`bin_segments`.

    Returns:
        ``(x, y)`` arrays of the one-point segments.
    """
    single = [(xs[0], ys[0]) for xs, ys in segments if len(xs) == 1]
    if not single:
        return np.empty(0), np.empty(0)
    coordinates = np.asarray(single, dtype=float)
    return coordinates[:, 0], coordinates[:, 1]


def draw_markers(x: np.ndarray, y: np.ndarray, color: Color, size: float, panel: Panel) -> None:
    """Draw a marker at every finite ``(x, y)`` point (nothing when there is none).

    Args:
        x: Marker x positions.
        y: Marker y values (NaN values are skipped).
        color: Marker color.
        size: Marker area in points^2.
        panel: Target panel.
    """
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.any():
        return
    panel.draw(
        Scatter(
            as_list(x[finite]),
            as_list(y[finite]),
            ScatterParameter(color=color, size=float(size)),
        )
    )


def selected_rows(count: int, max_rows: int | None) -> np.ndarray:
    """Return up to ``max_rows`` evenly spaced row indices of ``count`` rows.

    Args:
        count: Number of rows.
        max_rows: Most rows to keep, or ``None`` for every row.

    Returns:
        The kept row indices, ascending.
    """
    if max_rows is None or count <= max_rows:
        return np.arange(count)
    return np.unique(np.linspace(0, count - 1, max_rows).astype(int))


def ordered_classes(labels: Sequence[Any], classes: Sequence[Any]) -> list[Any]:
    """Return the model class order, or the order of first appearance without one.

    Args:
        labels: The class label of every instance.
        classes: The model's class names (empty for none).

    Returns:
        The classes in drawing order.
    """
    return list(classes) if classes else list(dict.fromkeys(list(labels)))
