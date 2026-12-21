"""Per-class feature-density technique for classification row headers."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.explaining._shared import bar_edges, category_positions
from fgx.explaining.summarizing import FeatureKind
from fgx.explaining.techniquing._shared import (
    TWO_CLASSES_NEEDED,
    RenderRequest,
    as_list,
    merge_params,
    render_plotter,
    resolve_categories,
)
from fgx.explaining.techniquing.Technique import Technique
from fgx.visualizing import (
    AreaParameter,
    AreaUnderCurve,
    Color,
    StackedHistogram,
    StackedHistogramParameter,
)
from fgx.visualizing.elementing.canvasing import Canvas, MatplotlibCanvas, PlotlyCanvas


class ClassDensityTechnique(Technique):
    """Draw, per predicted class, a smooth KDE of the study feature.

    Each class contributes a filled density curve weighted by its share of the
    data. Each KDE is Gaussian with the rule-of-thumb width
    ``1.06 * std * n ** (-1 / 5)`` (population ``std``), independent of the
    l-PDP bandwidth. All curves are normalized by the single largest density so the tallest
    peak reaches the top; the y axis then carries no meaningful scale and its
    ticks are hidden. A class-color legend is added. For a categorical study
    feature the KDE is replaced by a stacked histogram of the class membership
    per category, the categories at positions ``0 .. gamma - 1`` in the order
    of ``RenderRequest.categories``.
    """

    def locality_name(self) -> str | None:
        """Return ``None``: the technique draws the raw data only.

        Returns:
            ``None``.
        """
        return None

    def default_params(self) -> dict[str, Any]:
        """Return the default render style.

        Returns:
            The style keys and their default values.
        """
        return {
            "palette": "tab10",
            "alpha": 0.6,
            "n_points": 200,
            "hide_yticks": True,
            "legend": True,
            # Categorical study feature: when True each category's stacked bar
            # height is proportional to the number of instances in it (raw
            # counts). When False each category is normalized to sum to 1 so the
            # per-class composition is shown on a shared [0, 1] scale.
            "categorical_counts": True,
            # Relative bar width in [0, 1]; < 1 leaves a horizontal gap between
            # adjacent category bars.
            "bar_width": 0.8,
        }

    def render(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Draw one density per predicted class (stacked bars for a categorical feature).

        Args:
            request: The cell's raw data with per-instance predicted classes.
            canvas: Target cell canvas.
            backend: ``"matplotlib"`` or ``"plotly"``.
            params: Optional overrides of :meth:`default_params`.

        Raises:
            ValueError: If the request has no raw data or predicted classes, or
                the backend is not supported.
        """
        if request.raw_x is None:
            raise ValueError("ClassDensityTechnique requires raw_x")
        if request.raw_classes is None:
            raise ValueError(f"ClassDensityTechnique {TWO_CLASSES_NEEDED}")
        style = merge_params(self.default_params(), params)
        if request.feature_kind is FeatureKind.CATEGORICAL:
            self._render_categorical(request, canvas, backend, style)
            return
        x = np.asarray(request.raw_x, dtype=float)
        labels = np.asarray(request.raw_classes)
        # Use the model class order (shared with the other techniques) for stable
        # per-class colors; fall back to first appearance.
        classes = request.classes if request.classes else list(dict.fromkeys(labels.tolist()))
        grid = np.linspace(float(x.min()), float(x.max()), style["n_points"])
        total = len(x)

        densities = [
            _kde(x[labels == name], grid) * (int(np.sum(labels == name)) / total)
            for name in classes
        ]
        peak = max((float(d.max()) for d in densities), default=0.0) or 1.0
        colors = [
            Color.from_palette(style["palette"], index, max(len(classes), 2))
            for index in range(len(classes))
        ]
        for density, color in zip(densities, colors, strict=True):
            render_plotter(
                AreaUnderCurve(
                    as_list(grid),
                    as_list(density / peak),
                    params=AreaParameter(color=color, alpha=style["alpha"]),
                ),
                canvas,
                backend,
            )
        self._finalize_axis(canvas, backend, classes, colors, style)

    def _render_categorical(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        style: dict[str, Any],
    ) -> None:
        """Render a stacked histogram of the class membership per category."""
        feature = np.asarray(
            request.raw_feature if request.raw_feature is not None else request.raw_x
        )
        labels = np.asarray(request.raw_classes)
        classes = request.classes if request.classes else list(dict.fromkeys(labels.tolist()))
        categories = resolve_categories(request.categories, feature)
        positions = category_positions(feature, categories)
        # Center each category's bar on its integer index and separate adjacent
        # bars with a gap: the edges alternate a bar bin of width ``bar_width``
        # with an empty gap bin, so the gap renders as horizontal spacing.
        edges = bar_edges(len(categories), float(style["bar_width"]))
        known = np.isfinite(positions)
        datasets = [
            [int(position) for position in positions[known & (labels == name)].tolist()]
            for name in classes
        ]
        if style["categorical_counts"]:
            # Height proportional to the number of instances per category.
            weights: list[list[float]] | None = None
        else:
            # Normalize each category to sum to 1 so the composition (not the raw
            # count) is shown, keeping the row on the same [0, 1] scale as the
            # numerical KDE cells when the y axis is shared.
            totals = {position: 0 for position in range(len(categories))}
            for dataset in datasets:
                for position in dataset:
                    totals[position] += 1
            weights = [[1.0 / totals[position] for position in dataset] for dataset in datasets]
        colors = [
            Color.from_palette(style["palette"], index, max(len(classes), 2))
            for index in range(len(classes))
        ]
        render_plotter(
            StackedHistogram(
                datasets,
                bins=edges,
                params=StackedHistogramParameter(colors=colors, alpha=style["alpha"]),
                weights=weights,
            ),
            canvas,
            backend,
        )
        self._finalize_categorical_axis(canvas, backend, categories, classes, colors, style)

    @staticmethod
    def _finalize_categorical_axis(
        canvas: Canvas,
        backend: str,
        categories: list[Any],
        classes: list[Any],
        colors: list[Color],
        style: dict[str, Any],
    ) -> None:
        if backend == "matplotlib" and isinstance(canvas, MatplotlibCanvas):
            axes = canvas.ax()
            axes.set_xticks(list(range(len(categories))))
            axes.set_xticklabels([str(category) for category in categories])
            if style["legend"]:
                from matplotlib.patches import Patch

                handles = [
                    Patch(facecolor=color.to_rgba(), label=str(name))
                    for name, color in zip(classes, colors, strict=True)
                ]
                axes.legend(handles=handles, loc="upper right", fontsize="x-small", framealpha=0.6)

    @staticmethod
    def _finalize_axis(
        canvas: Canvas, backend: str, classes: list[Any], colors: list[Color], style: dict[str, Any]
    ) -> None:
        if backend == "matplotlib" and isinstance(canvas, MatplotlibCanvas):
            axes = canvas.ax()
            if style["hide_yticks"]:
                axes.set_yticks([])
            if style["legend"]:
                from matplotlib.patches import Patch

                handles = [
                    Patch(facecolor=color.to_rgba(), label=str(name))
                    for name, color in zip(classes, colors, strict=True)
                ]
                axes.legend(handles=handles, loc="upper right", fontsize="x-small", framealpha=0.6)
        elif backend == "plotly" and isinstance(canvas, PlotlyCanvas):
            if style["hide_yticks"]:
                canvas.fig().update_yaxes(showticklabels=False)


def _kde(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    # Descriptive class density for the header row, not the l-PDP kernel: a plain
    # Gaussian KDE with the rounded rule-of-thumb width 1.06 * std(ddof=0) * n^(-1/5).
    # It is kept as published so the penguins figures of the paper do not change.
    samples = np.asarray(samples, dtype=float)
    n = samples.size
    if n == 0:
        return np.zeros_like(grid)
    sigma = float(np.std(samples)) or 1.0
    bandwidth = 1.06 * sigma * n ** (-1.0 / 5.0) or 1.0
    diffs = (grid[:, None] - samples[None, :]) / bandwidth
    density = np.exp(-0.5 * diffs**2).sum(axis=1) / (n * bandwidth * np.sqrt(2.0 * np.pi))
    return np.asarray(density, dtype=float)
