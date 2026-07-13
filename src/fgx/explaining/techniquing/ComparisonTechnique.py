"""Comparison technique: PDP, m-PDP and l-PDP mean curves overlaid."""

from __future__ import annotations

from typing import Any

from fgx.explaining.techniquing._shared import (
    RenderRequest,
    as_list,
    bin_segments,
    merge_params,
    render_plotter,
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

    The base-data points are drawn underneath the curves for reference.
    """

    def locality_name(self) -> str | None:
        return None

    def default_params(self) -> dict[str, Any]:
        return {
            "pdp_color": "navy",
            "mpdp_color": "saddlebrown",
            "lpdp_color": "darkgreen",
            "linewidth": 2.5,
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
            curve = summary.pdp_curve()
            color = Color.from_name(style[color_key])
            if locality == "kernel":
                # l-PDP line width follows the reliability (locality mass).
                widths = as_list(0.4 + summary.reliability() * style["linewidth"])
                plotter: LinePlot | WeightedLinePlot | SegmentedLine = WeightedLinePlot(
                    as_list(curve.x),
                    as_list(curve.y),
                    widths,
                    mode="width",
                    params=WeightedWidthLineParameter(color=color),
                )
            elif locality == "marginal":
                # m-PDP is piecewise: draw it cut into one segment per bin.
                plotter = SegmentedLine(
                    bin_segments(summary),
                    LineParameter(color=color, linewidth=style["linewidth"]),
                )
            else:
                plotter = LinePlot(
                    as_list(curve.x),
                    as_list(curve.y),
                    LineParameter(color=color, linewidth=style["linewidth"]),
                )
            render_plotter(plotter, canvas, backend)
