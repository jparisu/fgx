"""Stacked per-class probability technique for classification explanations."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.explaining._shared import finite_max
from fgx.explaining.summarizing import ExplanationSummary1D, FeatureKind
from fgx.explaining.techniquing._shared import (
    TWO_CLASSES_NEEDED,
    RenderRequest,
    SummarySource,
    as_list,
    grouped_class_probabilities,
    merge_params,
    render_plotter,
)
from fgx.explaining.techniquing.Technique import Technique
from fgx.visualizing import (
    Color,
    GroupedDistributionPlot,
    LineParameter,
    LinePlot,
    StackedArea,
    StackedAreaParameter,
)
from fgx.visualizing.elementing.canvasing import Canvas


class StackedClassificationTechnique(Technique):
    """Stack each class probability curve as a filled band over the study feature.

    The class curves are the per-class l-PDP of paper Eq. (8) (the PDP with
    the ``uniform`` locality); they sum to 1 at every feature value. With
    ``scale_by_reliability`` every curve is multiplied by the reliability
    ``K / max K``, so poorly supported regions render as a shorter total area.
    Where no instance supports a feature value the curves are NaN and the
    stack has a gap. Each band is labelled with its class, so the plotly grid
    lists the classes in its legend.

    For a categorical study feature the continuous stack is replaced by a
    grouped box/violin (``categorical_kind``): one distribution per class per
    category of predicted probability, the categories at positions
    ``0 .. gamma - 1`` in the order of ``RenderRequest.categories``. Set the
    ``categorical_weighted`` param to weight those distributions by the
    technique's locality (for example a
    :class:`~fgx.mathing.localiting.kerneling.CategoricalKernel`), as the paper
    does for l-PDP (Sec. 3, after Eq. (10)).
    """

    def __init__(
        self,
        locality: str,
        scale_by_reliability: bool = False,
        categorical_kind: str = "violin",
        categorical_weighted: bool = False,
    ) -> None:
        """Store the locality and the default stacking and categorical styles.

        Args:
            locality: Name of the locality of the class curves (``"uniform"``
                for PDP-class, ``"kernel"`` for l-PDP-class).
            scale_by_reliability: Default of the ``scale_by_reliability`` param.
            categorical_kind: Default of the ``categorical_kind`` param
                (``"violin"`` or ``"box"``).
            categorical_weighted: Default of the ``categorical_weighted``
                param.
        """
        self._locality = locality
        self._scale_by_reliability = scale_by_reliability
        self._categorical_kind = categorical_kind
        self._categorical_weighted = categorical_weighted

    def locality_name(self) -> str | None:
        """Return ``None``: the technique asks its source for one summary per class.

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
            "alpha": 0.85,
            "scale_by_reliability": self._scale_by_reliability,
            "categorical_kind": self._categorical_kind,
            # Categorical study feature with a non-uniform locality: when True each
            # category's violin/box is the locality-weighted distribution of every
            # instance's prediction with the feature forced to that category; when
            # False the observed predictions of the instances in that category.
            "categorical_weighted": self._categorical_weighted,
            # Overlay, at each boundary between two stacked class areas, a pair of
            # dashed lines at boundary +/- (std_k * std) of the cumulative class
            # probability, each drawn in the neighboring area's color.
            "show_boundary_std": False,
            "std_k": 1.0,
            "std_linewidth": 1.5,
        }

    def render(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Draw the stacked class curves (or grouped violins for a categorical feature).

        Args:
            request: The cell's summary source and raw data.
            canvas: Target cell canvas.
            backend: ``"matplotlib"`` or ``"plotly"``.
            params: Optional overrides of :meth:`default_params`.

        Raises:
            ValueError: If the request has no summary source or no
                classification model, or the backend is not supported.
        """
        style = merge_params(self.default_params(), params)
        if request.feature_kind is FeatureKind.CATEGORICAL:
            self._render_categorical(request, canvas, backend, style)
            return
        if request.source is None:
            raise ValueError("StackedClassificationTechnique requires a summary source")
        classes = request.source.classes()
        if not classes:
            raise ValueError(f"StackedClassificationTechnique {TWO_CLASSES_NEEDED}")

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
            labels=[str(name) for name in classes],
        )
        render_plotter(plotter, canvas, backend)
        if style["show_boundary_std"]:
            scale = summaries[0].reliability() if style["scale_by_reliability"] else None
            self._render_boundary_std(summaries, x, colors, scale, style, canvas, backend)

    def _render_boundary_std(
        self,
        summaries: list[ExplanationSummary1D],
        x: np.ndarray,
        colors: list[Color],
        scale: np.ndarray | None,
        style: dict[str, Any],
        canvas: Canvas,
        backend: str,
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
                line = LinePlot(
                    as_list(x),
                    as_list(values),
                    LineParameter(color=color, linewidth=width, linestyle="--"),
                )
                render_plotter(line, canvas, backend)

    def _render_categorical(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        style: dict[str, Any],
    ) -> None:
        """Render a grouped box/violin of per-class probability for a categorical feature.

        The distribution depends on the technique's locality:

        * ``uniform`` (PDP-class): the *interventional* PDP distribution — for each
          category, the predicted probability over **every** instance when the
          study feature is forced to that category (from the per-instance ICE
          curves).
        * anything else (l-PDP-class): the Gaussian kernel is not meaningful on
          category codes (it would treat ``0, 1, 2`` as ordered), so a categorical
          indicator locality (weight ``1`` for the same category, ``0`` otherwise)
          is used instead — i.e. the observed predicted-probability distribution of
          the instances that actually belong to each category.
        * with the ``categorical_weighted`` param, a non-uniform locality is used
          as is: for each category, the predicted probability of every instance
          with the study feature forced to that category, weighted by its
          locality (for a ``CategoricalKernel`` with ``lambda = 0`` this equals the
          indicator distribution above).
        """
        weights: list[list[list[float]]] | None = None
        if request.source is not None and self._locality == "uniform":
            classes = request.classes or request.source.classes()
            group_labels, data = self._interventional_grouped(request.source, classes)
        elif request.source is not None and style["categorical_weighted"]:
            classes = request.classes or request.source.classes()
            group_labels, data, weights = self._weighted_grouped(request.source, classes)
        else:
            if request.raw_feature is None or request.raw_probabilities is None:
                raise ValueError(f"StackedClassificationTechnique {TWO_CLASSES_NEEDED}")
            classes = request.classes or list(request.raw_probabilities.keys())
            group_labels, data = grouped_class_probabilities(
                request.raw_feature, request.raw_probabilities, classes, request.categories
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
            weights=weights,
        )
        render_plotter(plotter, canvas, backend)

    def _weighted_grouped(
        self, source: SummarySource, classes: list[Any]
    ) -> tuple[list[str], list[list[list[float]]], list[list[list[float]]]]:
        """Group the locality-weighted per-class probability by categorical value.

        Like :meth:`_interventional_grouped`, but each instance's predicted
        probability at a category also carries its locality weight at that
        category (the ICE weights of the technique's locality summary). Returns
        the category labels and matching ``data[category][class]`` and
        ``weights[category][class]`` matrices for a
        :class:`GroupedDistributionPlot`.
        """
        summaries = [source.summary(self._locality, name) for name in classes]
        feature_values = np.asarray(summaries[0].feature_values())
        ice = [summary.ice_curves() for summary in summaries]
        data = [
            [series.curves[:, index].tolist() for series in ice]
            for index in range(len(feature_values))
        ]
        weights = [
            [np.asarray(series.weights)[:, index].tolist() for series in ice]
            for index in range(len(feature_values))
        ]
        labels = [str(value) for value in feature_values.tolist()]
        return labels, data, weights

    def _interventional_grouped(
        self, source: SummarySource, classes: list[Any]
    ) -> tuple[list[str], list[list[list[float]]]]:
        """Group the interventional per-class probability by categorical value.

        For each category value it collects, per class, the predicted probability
        of every instance when the study feature is forced to that category (the
        per-instance ICE curves of the ``uniform`` locality summary). Returns the
        category labels and a ``data[category][class]`` matrix ready for a
        :class:`GroupedDistributionPlot`.
        """
        summaries = [source.summary(self._locality, name) for name in classes]
        feature_values = np.asarray(summaries[0].feature_values())
        ice = [summary.ice_curves() for summary in summaries]
        data = [
            [series.curves[:, index].tolist() for series in ice]
            for index in range(len(feature_values))
        ]
        labels = [str(value) for value in feature_values.tolist()]
        return labels, data
