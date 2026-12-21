"""Comparison technique: PDP, m-PDP and l-PDP mean curves overlaid."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.explaining.summarizing import ExplanationSummary1D, FeatureKind
from fgx.explaining.techniquing._shared import (
    RenderRequest,
    as_list,
    bin_segments,
    feature_positions,
    merge_params,
    render_markers,
    render_plotter,
    single_point_segments,
)
from fgx.explaining.techniquing.Technique import Technique
from fgx.visualizing import (
    Color,
    LineParameter,
    LinePlot,
    ScatterParameter,
    ScatterPlot,
    SegmentedLine,
    WeightedLinePlot,
    WeightedWidthLineParameter,
)
from fgx.visualizing.elementing.canvasing import Canvas


class ComparisonTechnique(Technique):
    """Overlay the PDP (blue), m-PDP (brown) and l-PDP (green) mean curves.

    The base-data points are drawn underneath the curves for reference. Where
    no instance supports a feature value a curve is NaN and drawn as a gap. A
    categorical feature is drawn at positions ``0 .. gamma - 1`` with every
    mean also marked by points, and a single-point m-PDP bin is marked by a
    point so it stays visible.
    """

    def locality_name(self) -> str | None:
        """Return ``None``: the technique asks its source for three localities.

        Returns:
            ``None``.
        """
        return None

    def draws_one_class(self) -> bool:
        """Return ``True``: a classifier is drawn through one class probability.

        Returns:
            ``True``.
        """
        return True

    def default_params(self) -> dict[str, Any]:
        """Return the default render style.

        Returns:
            The style keys and their default values.
        """
        return {
            "pdp_color": "navy",
            "mpdp_color": "saddlebrown",
            "lpdp_color": "darkgreen",
            "linewidth": 2.5,
            # Categorical feature: also mark every mean at every category.
            "categorical_markers": True,
            # Marker area (points^2) of the categorical and single-point means.
            "marker_size": 36.0,
            "show_points": True,
            "point_color": "grey",
            "point_alpha": 0.5,
            "point_size": 12.0,
        }

    def render(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        """Draw the data points and the PDP, m-PDP and l-PDP mean curves.

        Args:
            request: The cell's summary source and raw data.
            canvas: Target cell canvas.
            backend: ``"matplotlib"`` or ``"plotly"``.
            params: Optional overrides of :meth:`default_params`.

        Raises:
            ValueError: If the request has no summary source, or the backend is
                not supported.
        """
        if request.source is None:
            raise ValueError("ComparisonTechnique requires a summary source")
        style = merge_params(self.default_params(), params)
        if style["show_points"] and request.raw_x is not None and request.raw_y is not None:
            render_plotter(
                ScatterPlot(
                    list(request.raw_x),
                    list(request.raw_y),
                    ScatterParameter(
                        color=Color.from_name(style["point_color"]),
                        alpha=style["point_alpha"],
                        size=style["point_size"],
                    ),
                ),
                canvas,
                backend,
            )
        for locality, color_key in (
            ("uniform", "pdp_color"),
            ("marginal", "mpdp_color"),
            ("kernel", "lpdp_color"),
        ):
            summary = request.source.summary(locality)
            color = Color.from_name(style[color_key])
            render_plotter(self._mean_plotter(summary, locality, color, style), canvas, backend)
            self._render_markers(summary, locality, color, style, canvas, backend)

    @staticmethod
    def _mean_plotter(
        summary: ExplanationSummary1D, locality: str, color: Color, style: dict[str, Any]
    ) -> LinePlot | WeightedLinePlot | SegmentedLine:
        """Return the plotter of one locality's mean curve."""
        x = feature_positions(summary)
        y = summary.pdp_curve().y
        if locality == "kernel":
            # l-PDP line width follows the reliability (locality mass).
            widths = as_list(0.4 + summary.reliability() * style["linewidth"])
            return WeightedLinePlot(
                as_list(x),
                as_list(y),
                widths,
                mode="width",
                params=WeightedWidthLineParameter(color=color),
            )
        if locality == "marginal":
            # m-PDP is piecewise: draw it cut into one segment per bin.
            return SegmentedLine(
                bin_segments(summary),
                LineParameter(color=color, linewidth=style["linewidth"]),
            )
        return LinePlot(
            as_list(x),
            as_list(y),
            LineParameter(color=color, linewidth=style["linewidth"]),
        )

    @staticmethod
    def _render_markers(
        summary: ExplanationSummary1D,
        locality: str,
        color: Color,
        style: dict[str, Any],
        canvas: Canvas,
        backend: str,
    ) -> None:
        """Mark every categorical mean, and every single-point m-PDP bin."""
        if summary.feature_kind() is FeatureKind.CATEGORICAL:
            if style["categorical_markers"]:
                x = feature_positions(summary)
                y = np.asarray(summary.pdp_curve().y, dtype=float)
                render_markers(x, y, color, style, canvas, backend)
        elif locality == "marginal":
            x, y = single_point_segments(bin_segments(summary))
            render_markers(x, y, color, style, canvas, backend)
