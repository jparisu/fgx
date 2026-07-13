"""Shared helpers and request model for technique rendering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fgx.coring.summarizing import ExplanationSummary, FeatureKind
from fgx.visualizing.elementing import DataPlotter
from fgx.visualizing.elementing.canvasing import Canvas, MatplotlibCanvas, PlotlyCanvas


class SummarySource:
    """Lazily builds and caches explanation summaries for one grid cell.

    A technique uses this to obtain the summaries it needs: a single-locality
    technique asks for one locality, a comparison technique asks for several, and
    a classification technique iterates the classes. All generation and caching
    happens here so techniques stay declarative.
    """

    def __init__(
        self,
        summary_fn: Callable[[str, str | int | None], ExplanationSummary],
        classes_fn: Callable[[], list[str]],
    ) -> None:
        self._summary_fn = summary_fn
        self._classes_fn = classes_fn

    def summary(self, locality: str, class_selector: str | int | None = None) -> ExplanationSummary:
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
    """

    summary: ExplanationSummary | None = None
    source: SummarySource | None = None
    raw_x: np.ndarray | None = None
    raw_y: np.ndarray | None = None
    raw_classes: np.ndarray | None = None
    classes: list[Any] | None = None
    raw_feature: np.ndarray | None = None
    raw_probabilities: dict[str, np.ndarray] | None = None
    feature_kind: FeatureKind = FeatureKind.NUMERICAL
    extras: dict[str, Any] = field(default_factory=dict)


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


def grouped_class_probabilities(
    raw_feature: np.ndarray,
    raw_probabilities: dict[str, np.ndarray],
    classes: list[Any],
) -> tuple[list[str], list[list[list[float]]]]:
    """Group per-class predicted probabilities by categorical-feature value.

    Returns the sorted category labels and a ``data[category][class]`` matrix of
    the probability samples, ready for a ``GroupedDistributionPlot``.
    """
    feature = np.asarray(raw_feature)
    categories = sorted(set(feature.tolist()))
    data = [
        [raw_probabilities[name][feature == category].tolist() for name in classes]
        for category in categories
    ]
    return [str(category) for category in categories], data


def bin_segments(
    summary: ExplanationSummary,
) -> list[tuple[list[float], list[float]]]:
    """Split a marginal mean curve into one full segment per bin.

    A marginal mean is piecewise: within a bin the contributing instances are
    constant, and the set changes at each bin edge. Points are grouped into bins
    by that active-instance set; each bin keeps all of its points (so a segment
    spans exactly its bin, matching the m-ICE extent) and segments are returned
    separately so they render disconnected.
    """
    curve = summary.pdp_curve()
    x = np.asarray(curve.x, dtype=float)
    y = np.asarray(curve.y, dtype=float)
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
