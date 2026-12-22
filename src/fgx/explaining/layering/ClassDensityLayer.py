"""Class density layer: the distribution of the feature per predicted class."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.explaining._shared import (
    bar_edges,
    categories,
    category_positions,
    class_names,
    feature_kind,
)
from fgx.explaining.layering._shared import (
    TWO_CLASSES_NEEDED,
    RawData,
    as_list,
    check_classifier,
    class_colors,
    ordered_classes,
    raw_data,
)
from fgx.explaining.layering.Layer import Layer
from fgx.explaining.summarizing import FeatureKind
from fgx.visualizing import (
    AreaParameter,
    AreaUnderCurve,
    StackedHistogram,
    StackedHistogramParameter,
)
from fgx.visualizing.elementing.paneling import Panel


class ClassDensityLayer(Layer):
    """Draw, per predicted class, a smooth density of the study feature.

    Each class contributes a filled density curve weighted by its share of the
    data. Each density is a Gaussian KDE with the rule-of-thumb width
    ``1.06 * std * n ** (-1 / 5)`` (population ``std``), independent of the
    l-PDP bandwidth. All curves are divided by the single largest density, so
    the tallest peak reaches the top; the y axis then carries no meaningful
    scale and its ticks are hidden. A class-color legend is added. For a
    categorical feature the densities become a stacked histogram of the class
    membership per category, at positions ``0 .. gamma - 1``.
    """

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        """Store the params that override the defaults.

        Args:
            params: Overrides of :meth:`default_params`.

        Raises:
            TypeError: If ``params`` is not a mapping.
            ValueError: If ``params`` holds an unknown name.
        """
        super().__init__(None, params)

    def check(self, context: ExplanationContext) -> None:
        """Raise an error when the layer cannot draw ``context``.

        Args:
            context: An explanation context studying one feature.

        Raises:
            ValueError: If the model is not a classifier.
        """
        super().check(context)
        check_classifier(type(self).__name__, context)

    def default_params(self) -> dict[str, Any]:
        """Return the default style of the densities.

        Returns:
            ``palette``, ``alpha``, ``n_points`` (points of each density
            curve), ``hide_yticks``, ``legend``, and for a categorical feature
            ``categorical_counts`` and ``bar_width``.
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

    def draw(
        self,
        context: ExplanationContext,
        panel: Panel,
        class_selector: str | int | None = None,
    ) -> None:
        """Draw one density per predicted class (stacked bars for a categorical feature).

        Args:
            context: An explanation context studying one feature.
            panel: The panel to draw on.
            class_selector: Unused: every class is drawn.

        Raises:
            ValueError: If the model is not a classifier with two classes or
                more.
        """
        style = self.style()
        raw = raw_data(context)
        if raw.classes is None:
            raise ValueError(f"{type(self).__name__} {TWO_CLASSES_NEEDED}")
        if feature_kind(context) is FeatureKind.CATEGORICAL:
            self._draw_categorical(context, raw, style, panel)
            return
        x = np.asarray(raw.x, dtype=float)
        labels = np.asarray(raw.classes)
        # The model class order (shared with the other layers) keeps one color
        # per class in every row; the order of first appearance without one.
        classes = ordered_classes(labels.tolist(), class_names(context))
        grid = np.linspace(float(x.min()), float(x.max()), style["n_points"])
        total = len(x)
        densities = [
            _kde(x[labels == name], grid) * (int(np.sum(labels == name)) / total)
            for name in classes
        ]
        peak = max((float(d.max()) for d in densities), default=0.0) or 1.0
        colors = class_colors(style["palette"], len(classes))
        for density, color in zip(densities, colors, strict=True):
            panel.draw(
                AreaUnderCurve(
                    as_list(grid),
                    as_list(density / peak),
                    params=AreaParameter(color=color, alpha=style["alpha"]),
                )
            )
        if style["hide_yticks"]:
            panel.hide_y_ticks()
        if style["legend"]:
            panel.add_color_legend([str(name) for name in classes], colors)

    @staticmethod
    def _draw_categorical(
        context: ExplanationContext, raw: RawData, style: dict[str, Any], panel: Panel
    ) -> None:
        """Draw a stacked histogram of the class membership per category."""
        feature = np.asarray(raw.feature if raw.feature is not None else raw.x)
        labels = np.asarray(raw.classes)
        classes = ordered_classes(labels.tolist(), class_names(context))
        order = categories(context)
        positions = category_positions(feature, order)
        # Center each category's bar on its integer index and separate adjacent
        # bars with a gap: the edges alternate a bar bin of width ``bar_width``
        # with an empty gap bin, so the gap renders as horizontal spacing.
        edges = bar_edges(len(order), float(style["bar_width"]))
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
            totals = {position: 0 for position in range(len(order))}
            for dataset in datasets:
                for position in dataset:
                    totals[position] += 1
            weights = [[1.0 / totals[position] for position in dataset] for dataset in datasets]
        colors = class_colors(style["palette"], len(classes))
        panel.draw(
            StackedHistogram(
                datasets,
                bins=edges,
                params=StackedHistogramParameter(colors=colors, alpha=style["alpha"]),
                weights=weights,
            )
        )
        if style["legend"]:
            panel.add_color_legend([str(name) for name in classes], colors)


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
