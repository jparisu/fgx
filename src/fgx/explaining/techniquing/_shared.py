"""Shared helpers and request model for technique rendering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fgx.explaining._shared import category_positions, observed_categories
from fgx.explaining.summarizing import ExplanationSummary1D, FeatureKind
from fgx.visualizing import Color, ScatterParameter, ScatterPlot
from fgx.visualizing.elementing import DataPlotter
from fgx.visualizing.elementing.canvasing import Canvas, MatplotlibCanvas, PlotlyCanvas

TWO_CLASSES_NEEDED = (
    "needs a classifier with at least two classes "
    "(one probability column per class, e.g. predict_proba)"
)
"""End of the error message of a technique drawn on a model with fewer than two classes."""


class SummarySource:
    """Lazily builds and caches explanation summaries for one grid cell.

    A technique uses this to obtain the summaries it needs: a single-locality
    technique asks for one locality, a comparison technique asks for several, and
    a classification technique iterates the classes. All generation and caching
    happens here so techniques stay declarative.
    """

    def __init__(
        self,
        summary_fn: Callable[[str, str | int | None], ExplanationSummary1D],
        classes_fn: Callable[[], list[str]],
    ) -> None:
        self._summary_fn = summary_fn
        self._classes_fn = classes_fn

    def summary(
        self, locality: str, class_selector: str | int | None = None
    ) -> ExplanationSummary1D:
        """Return the summary for a locality (and optional class)."""
        return self._summary_fn(locality, class_selector)

    def classes(self) -> list[str]:
        """Return the class names (empty for regression)."""
        return self._classes_fn()


@dataclass
class RenderRequest:
    """Everything a technique may need to render one cell.

    Attributes:
        summary: The primary-locality summary for simple techniques; ``None``
            for techniques that use ``source`` or raw data only.
        source: Lazy provider for additional summaries (multi-locality or
            per-class techniques).
        raw_x: Raw study-feature values for the raw-data technique.
        raw_y: Raw response values for the raw-data technique.
        raw_classes: Optional per-point class labels for classification scatter.
        classes: Ordered class names shared across classification techniques.
        raw_feature: Original (unencoded) study-feature values per instance;
            used to group categorical techniques by category.
        raw_probabilities: Per-class predicted-probability arrays keyed by class
            name; used by categorical class-distribution techniques.
        feature_kind: Numerical or categorical study feature.
        extras: Free-form extra data for custom techniques.
        categories: Ordered categories of a categorical study feature, drawn at
            x positions ``0 .. gamma - 1``; ``None`` lets each technique use the
            observed values (sorted when comparable).
    """

    summary: ExplanationSummary1D | None = None
    source: SummarySource | None = None
    raw_x: np.ndarray | None = None
    raw_y: np.ndarray | None = None
    raw_classes: np.ndarray | None = None
    classes: list[Any] | None = None
    raw_feature: np.ndarray | None = None
    raw_probabilities: dict[str, np.ndarray] | None = None
    feature_kind: FeatureKind = FeatureKind.NUMERICAL
    extras: dict[str, Any] = field(default_factory=dict)
    categories: list[Any] | None = None


def render_plotter(plotter: DataPlotter, canvas: Canvas, backend: str) -> None:
    """Render a plotter onto a canvas using the backend-appropriate method.

    Raises:
        ValueError: If ``backend`` is not ``"matplotlib"`` or ``"plotly"``.
    """
    if backend == "matplotlib":
        assert isinstance(canvas, MatplotlibCanvas)
        plotter.render_matplotlib(canvas)
    elif backend == "plotly":
        assert isinstance(canvas, PlotlyCanvas)
        plotter.render_plotly(canvas)
    else:
        raise ValueError(f"Unsupported backend: {backend!r}")


def merge_params(defaults: dict[str, Any], params: dict[str, Any] | None) -> dict[str, Any]:
    """Return ``defaults`` overlaid with call-site ``params``."""
    return {**defaults, **(params or {})}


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


def resolve_categories(request_categories: list[Any] | None, values: Any) -> list[Any]:
    """Return the ordered categories of a categorical study feature.

    Args:
        request_categories: The categories given in the render request, if any.
        values: The observed feature values, used when no categories are given.

    Returns:
        ``request_categories``, or the observed values sorted when comparable
        (first appearance otherwise).
    """
    if request_categories is not None:
        return list(request_categories)
    return observed_categories(values)


def grouped_class_probabilities(
    raw_feature: np.ndarray,
    raw_probabilities: dict[str, np.ndarray],
    classes: list[Any],
    categories: list[Any] | None = None,
) -> tuple[list[str], list[list[list[float]]]]:
    """Group per-class predicted probabilities by categorical-feature value.

    Args:
        raw_feature: The categorical feature value of every instance.
        raw_probabilities: Predicted probability of every class, keyed by class.
        classes: Class names, in drawing order.
        categories: Ordered categories (observed values, sorted when
            comparable, when omitted); values that are not a category are left
            out.

    Returns:
        The category labels and a ``data[category][class]`` matrix of the
        probability samples, ready for a ``GroupedDistributionPlot``.
    """
    order = resolve_categories(categories, raw_feature)
    positions = category_positions(raw_feature, order)
    data = [
        [raw_probabilities[name][positions == index].tolist() for name in classes]
        for index in range(len(order))
    ]
    return [str(category) for category in order], data


def bin_segments(
    summary: ExplanationSummary1D,
) -> list[tuple[list[float], list[float]]]:
    """Split a marginal mean curve into one full segment per bin.

    A marginal mean is piecewise: within a bin the contributing instances are
    constant, and the set changes at each bin edge. Points are grouped into bins
    by that active-instance set; each bin keeps all of its points (so a segment
    spans exactly its bin, matching the m-ICE extent) and segments are returned
    separately so they render disconnected.
    """
    x = feature_positions(summary)
    y = np.asarray(summary.pdp_curve().y, dtype=float)
    weights = np.asarray(summary.ice_curves().weights, dtype=float)
    if weights.ndim != 2 or weights.shape[1] != len(x):
        return [([float(v) for v in x], [float(v) for v in y])]
    active = weights >= 0.5

    segments: list[tuple[list[float], list[float]]] = []
    start = 0
    for index in range(1, len(x)):
        if bool(np.any(active[:, index] != active[:, index - 1])):
            segments.append(
                ([float(v) for v in x[start:index]], [float(v) for v in y[start:index]])
            )
            start = index
    segments.append(([float(v) for v in x[start:]], [float(v) for v in y[start:]]))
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


def render_markers(
    x: np.ndarray,
    y: np.ndarray,
    color: Color,
    style: dict[str, Any],
    canvas: Canvas,
    backend: str,
) -> None:
    """Draw a marker at every finite ``(x, y)`` point (nothing when there is none).

    Args:
        x: Marker x positions.
        y: Marker y values (NaN values are skipped).
        color: Marker color.
        style: Technique style holding ``marker_size``.
        canvas: Target cell canvas.
        backend: ``"matplotlib"`` or ``"plotly"``.
    """
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.any():
        return
    render_plotter(
        ScatterPlot(
            as_list(x[finite]),
            as_list(y[finite]),
            ScatterParameter(color=color, size=float(style["marker_size"])),
        ),
        canvas,
        backend,
    )
