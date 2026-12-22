"""Class stack layer: the class probabilities of a locality, stacked."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from fgx.coring import ExplanationContext
from fgx.explaining._shared import categories, class_names, feature_kind, finite_max
from fgx.explaining.layering._shared import (
    TWO_CLASSES_NEEDED,
    as_list,
    check_classifier,
    class_colors,
    explanation_summary,
    grouped_class_probabilities,
    raw_data,
)
from fgx.explaining.layering.Layer import Layer
from fgx.explaining.summarizing import ExplanationSummary1D, FeatureKind
from fgx.visualizing import (
    Color,
    GroupedDistribution,
    Line,
    LineParameter,
    StackedArea,
    StackedAreaParameter,
)
from fgx.visualizing.elementing.paneling import Panel


class ClassStackLayer(Layer):
    """Stack the mean probability of every class as a filled band over the feature.

    The class curves are the per-class PDP of the locality (paper Eq. (8) for
    the ``kernel`` locality); they sum to 1 at every feature value. With
    ``scale_by_reliability`` every curve is multiplied by the reliability
    ``K / max K``, so poorly supported regions render as a shorter total area.
    Where no instance supports a feature value the stack has a gap. Each band is
    labelled with its class, so a figure legend lists the classes.

    For a categorical feature the stack becomes a grouped violin (or box, with
    ``categorical_kind``): per category, one distribution per class of the
    predicted probability, at positions ``0 .. gamma - 1``. With the
    ``uniform`` locality it is the interventional distribution (every instance
    with the feature forced to the category); with ``categorical_weighted``
    (the ``kernel`` default) every instance is weighted by its locality weight,
    as the paper does for l-PDP (Sec. 3, after Eq. (10)); otherwise it is the
    observed probability of the instances of each category.
    """

    def __init__(self, locality: str = "uniform", params: Mapping[str, Any] | None = None) -> None:
        """Store the locality and the params that override the defaults.

        Args:
            locality: Name of the context locality of the class curves.
            params: Overrides of :meth:`default_params`.

        Raises:
            TypeError: If ``locality`` is not a string or ``params`` is not a
                mapping.
            ValueError: If ``params`` holds an unknown name.
        """
        super().__init__(locality, params)

    def check(self, context: ExplanationContext) -> None:
        """Raise an error when the layer cannot draw ``context``.

        Args:
            context: An explanation context studying one feature.

        Raises:
            ValueError: If the model is not a classifier, or the context
                has no locality of the layer's name.
        """
        super().check(context)
        check_classifier(type(self).__name__, context)

    def default_params(self) -> dict[str, Any]:
        """Return the default style of the stack.

        Returns:
            ``palette``, ``alpha``, ``scale_by_reliability``,
            ``categorical_kind`` (``"violin"`` or ``"box"``),
            ``categorical_weighted``, and the dashed boundary lines
            ``show_boundary_std`` / ``std_k`` / ``std_linewidth``.
        """
        return {
            "palette": "tab10",
            "alpha": 0.85,
            "scale_by_reliability": False,
            "categorical_kind": "violin",
            # Categorical feature with a non-uniform locality: when True each
            # category's violin/box is the locality-weighted distribution of every
            # instance's prediction with the feature forced to that category; when
            # False the observed predictions of the instances in that category.
            "categorical_weighted": self._locality == "kernel",
            # Overlay, at each boundary between two stacked class areas, a pair of
            # dashed lines at boundary +/- (std_k * std) of the cumulative class
            # probability, each drawn in the neighboring area's color.
            "show_boundary_std": False,
            "std_k": 1.0,
            "std_linewidth": 1.5,
        }

    def draw(
        self,
        context: ExplanationContext,
        panel: Panel,
        class_selector: str | int | None = None,
    ) -> None:
        """Draw the stacked class curves (grouped violins for a categorical feature).

        Args:
            context: An explanation context studying one feature.
            panel: The panel to draw on.
            class_selector: Unused: every class is drawn.

        Raises:
            KeyError: If the context has no locality of the layer's name.
            ValueError: If the model is not a classifier with two classes or
                more.
        """
        style = self.style()
        classes = class_names(context)
        if not classes:
            raise ValueError(f"{type(self).__name__} {TWO_CLASSES_NEEDED}")
        colors = class_colors(style["palette"], len(classes))
        if feature_kind(context) is FeatureKind.CATEGORICAL:
            self._draw_categorical(context, classes, colors, style, panel)
            return
        summaries = [explanation_summary(context, str(self._locality), name) for name in classes]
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
        panel.draw(
            StackedArea(
                as_list(x),
                [as_list(curve) for curve in curves],
                StackedAreaParameter(colors=colors, alpha=style["alpha"]),
                labels=[str(name) for name in classes],
            )
        )
        if style["show_boundary_std"]:
            scale = summaries[0].reliability() if style["scale_by_reliability"] else None
            _draw_boundary_std(summaries, x, colors, scale, style, panel)

    def _draw_categorical(
        self,
        context: ExplanationContext,
        classes: Sequence[str],
        colors: list[Color],
        style: dict[str, Any],
        panel: Panel,
    ) -> None:
        """Draw, per category, one violin or box per class of the predicted probability."""
        weights: list[list[list[float]]] | None = None
        if self._locality == "uniform" or style["categorical_weighted"]:
            summaries = [
                explanation_summary(context, str(self._locality), name) for name in classes
            ]
            feature_values = np.asarray(summaries[0].feature_values())
            ice = [summary.ice_curves() for summary in summaries]
            data = [
                [series.curves[:, index].tolist() for series in ice]
                for index in range(len(feature_values))
            ]
            if self._locality != "uniform":
                weights = [
                    [np.asarray(series.weights)[:, index].tolist() for series in ice]
                    for index in range(len(feature_values))
                ]
            group_labels = [str(value) for value in feature_values.tolist()]
        else:
            raw = raw_data(context)
            assert raw.feature is not None and raw.probabilities is not None
            group_labels, data = grouped_class_probabilities(
                raw.feature, raw.probabilities, classes, categories(context)
            )
        panel.draw(
            GroupedDistribution(
                group_labels=group_labels,
                series_labels=[str(name) for name in classes],
                data=data,
                kind=str(style["categorical_kind"]),
                colors=colors,
                alpha=style["alpha"],
                weights=weights,
            )
        )


def _draw_boundary_std(
    summaries: list[ExplanationSummary1D],
    x: np.ndarray,
    colors: list[Color],
    scale: np.ndarray | None,
    style: dict[str, Any],
    panel: Panel,
) -> None:
    """Draw, at each internal stack boundary, dashed +/- std lines.

    The boundary between stacked area ``j`` (below) and ``j + 1`` (above) sits
    at the cumulative mean probability ``C_j``. Its spread is the locality-
    weighted std of the per-instance cumulative probability up to class ``j``.
    A dashed line is drawn at ``C_j - std`` (inside area ``j``, colored with
    area ``j + 1``'s color) and at ``C_j + std`` (inside area ``j + 1``,
    colored with area ``j``'s color), so each line contrasts with its fill.
    Where no instance supports a feature value the lines have a gap.
    """
    ice = [summary.ice_curves() for summary in summaries]
    # (K, n_instances, n_x) per-instance class probabilities and the shared
    # locality weights (class-independent, so the first summary's suffice).
    curves = np.stack([np.asarray(bundle.curves, dtype=float) for bundle in ice])
    weights = np.asarray(ice[0].weights, dtype=float)
    cumulative = np.cumsum(curves, axis=0)
    weight_sum = weights.sum(axis=0)
    supported = weight_sum > 0.0
    safe = np.where(supported, weight_sum, 1.0)
    mean_cum = (cumulative * weights[np.newaxis]).sum(axis=1) / safe
    variance = (weights[np.newaxis] * (cumulative - mean_cum[:, np.newaxis, :]) ** 2).sum(
        axis=1
    ) / safe
    std_cum = np.sqrt(np.clip(variance, 0.0, None))
    # No supporting instance: the boundary is undefined (a gap), as the curves.
    mean_cum = np.where(supported, mean_cum, np.nan)
    std_cum = np.where(supported, std_cum, np.nan)
    if scale is not None:
        mean_cum = mean_cum * scale
        std_cum = std_cum * scale
    top = finite_max(mean_cum[-1]) if mean_cum.size else 1.0
    spread = std_cum * float(style["std_k"])
    width = float(style["std_linewidth"])
    for boundary_index in range(len(summaries) - 1):
        center = mean_cum[boundary_index]
        lower = np.clip(center - spread[boundary_index], 0.0, top)
        upper = np.clip(center + spread[boundary_index], 0.0, top)
        for values, color in (
            (lower, colors[boundary_index + 1]),
            (upper, colors[boundary_index]),
        ):
            panel.draw(
                Line(
                    as_list(x),
                    as_list(values),
                    LineParameter(color=color, linewidth=width, linestyle="--"),
                )
            )
