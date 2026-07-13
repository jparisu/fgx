"""Stacked per-class probability technique for classification explanations."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.coring.summarizing import FeatureKind
from fgx.explaining.techniquing._shared import (
    RenderRequest,
    as_list,
    grouped_class_probabilities,
    merge_params,
    render_plotter,
)
from fgx.explaining.techniquing.Technique import Technique
from fgx.visualizing import Color, GroupedDistributionPlot, StackedArea, StackedAreaParameter
from fgx.visualizing.elementing.canvasing import Canvas


class StackedClassificationTechnique(Technique):
    """Stack each class probability curve as a filled band over the study feature.

    For ``kernel`` locality (l-PDP) the stacked heights are scaled by the
    per-region reliability, so poorly supported regions render as shorter total
    area. For a categorical study feature the continuous stack is replaced by a
    grouped box/violin (``categorical_kind``): one distribution per class per
    category of predicted probability.
    """

    def __init__(
        self,
        locality: str,
        scale_by_reliability: bool = False,
        categorical_kind: str = "violin",
    ) -> None:
        self._locality = locality
        self._scale_by_reliability = scale_by_reliability
        self._categorical_kind = categorical_kind

    def locality_name(self) -> str | None:
        return None

    def default_params(self) -> dict[str, Any]:
        return {
            "palette": "tab10",
            "alpha": 0.85,
            "scale_by_reliability": self._scale_by_reliability,
            "categorical_kind": self._categorical_kind,
        }

    def render(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        style = merge_params(self.default_params(), params)
        if request.feature_kind is FeatureKind.CATEGORICAL:
            self._render_categorical(request, canvas, backend, style)
            return
        if request.source is None:
            raise ValueError("StackedClassificationTechnique requires a summary source")
        classes = request.source.classes()
        if not classes:
            raise ValueError("StackedClassificationTechnique requires a classification model")

        summaries = [request.source.summary(self._locality, class_name) for class_name in classes]
        feature_values = np.asarray(summaries[0].feature_values())
        x = (
            feature_values
            if np.issubdtype(feature_values.dtype, np.number)
            else np.arange(len(feature_values), dtype=float)
        )
        curves = [np.asarray(summary.pdp_curve().y, dtype=float) for summary in summaries]
        if style["scale_by_reliability"]:
            reliability = summaries[0].reliability()
            curves = [curve * reliability for curve in curves]

        colors = [
            Color.from_palette(style["palette"], index, max(len(classes), 2))
            for index in range(len(classes))
        ]
        plotter = StackedArea(
            as_list(x),
            [as_list(curve) for curve in curves],
            StackedAreaParameter(colors=colors, alpha=style["alpha"]),
        )
        render_plotter(plotter, canvas, backend)

    def _render_categorical(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        style: dict[str, Any],
    ) -> None:
        """Render a grouped box/violin of per-class probability for a categorical feature."""
        if request.raw_feature is None or request.raw_probabilities is None:
            raise ValueError("StackedClassificationTechnique requires a classification model")
        classes = request.classes or list(request.raw_probabilities.keys())
        group_labels, data = grouped_class_probabilities(
            request.raw_feature, request.raw_probabilities, classes
        )
        colors = [
            Color.from_palette(style["palette"], index, max(len(classes), 2))
            for index in range(len(classes))
        ]
        plotter = GroupedDistributionPlot(
            group_labels=group_labels,
            series_labels=[str(name) for name in classes],
            data=data,
            kind=str(style["categorical_kind"]),
            colors=colors,
            alpha=style["alpha"],
        )
        render_plotter(plotter, canvas, backend)
