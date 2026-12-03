"""Shared base for PDP / m-PDP / l-PDP expectation techniques."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.coring.summarizing import ExplanationSummary
from fgx.explaining.techniquing._shared import (
    RenderRequest,
    as_list,
    bin_segments,
    merge_params,
    render_plotter,
)
from fgx.explaining.techniquing.Technique import Technique
from fgx.visualizing import (
    AreaParameter,
    BandPlot,
    Color,
    LineCloudPlot,
    LineParameter,
    LinePlot,
    ScatterParameter,
    ScatterPlot,
    SegmentedLine,
    WeightedLinePlot,
    WeightedWidthLineParameter,
)
from fgx.visualizing.elementing.canvasing import Canvas


class ExpectationTechnique(Technique):
    """Base recipe for expectation methods drawn as ICE lines plus a mean curve.

    The same rendering serves PDP, m-PDP, and l-PDP; only the locality (which
    sets the per-instance weights) and the palette differ. ICE lines are clipped
    to the region where their locality weight is non-negligible, so uniform
    locality yields full ICE lines, marginal locality yields per-bin segments,
    and kernel locality yields local faint lines.
    """

    def __init__(self, locality: str, ice_color: str, line_color: str, band_color: str) -> None:
        self._locality = locality
        self._ice_color = ice_color
        self._line_color = line_color
        self._band_color = band_color

    def locality_name(self) -> str | None:
        return self._locality

    def default_params(self) -> dict[str, Any]:
        return {
            "show_ice": True,
            "show_band": False,
            "band_mode": "std",
            "band_alpha": 0.25,
            "ice_color": self._ice_color,
            "ice_mode": "opacity",  # "opacity" or "width"
            # ice_alpha None -> opacity auto-scales with the effective line
            # overlap (fewer overlapping lines render more opaque, floored at
            # ice_min_alpha); a float applies that opacity to every line.
            "ice_alpha": None,
            "ice_min_alpha": 0.15,
            "ice_max_alpha": 1.0,
            "ice_alpha_factor": 12.0,
            "ice_linewidth": 0.8,
            # "width" mode: each l-ICE line's width scales with its locality
            # weight from ice_min_width (weight 0) to ice_max_width (weight 1).
            "ice_min_width": 0.2,
            "ice_max_width": 2.7,
            "ice_threshold": 0.05,
            "max_ice": None,
            "line_color": self._line_color,
            "linewidth": 2.5,
            "band_color": self._band_color,
            "reliability_width": False,
            "segmented_mean": False,
            "show_points": False,
            "point_color": "grey",
            "point_alpha": 0.4,
            "point_size": 12.0,
        }

    def render(
        self,
        request: RenderRequest,
        canvas: Canvas,
        backend: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        summary = self._summary(request)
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
        if style["show_band"]:
            self._render_band(summary, canvas, backend, style)
        if style["show_ice"]:
            self._render_ice(summary, canvas, backend, style)
        self._render_mean(summary, canvas, backend, style)

    def _summary(self, request: RenderRequest) -> ExplanationSummary:
        if request.summary is not None:
            return request.summary
        if request.source is not None:
            return request.source.summary(self._locality)
        raise ValueError(f"{type(self).__name__} requires an explanation summary")

    def _render_band(
        self, summary: ExplanationSummary, canvas: Canvas, backend: str, style: dict[str, Any]
    ) -> None:
        color = Color.from_name(style["band_color"])
        for level, alpha in ((2.0, style["band_alpha"] * 0.5), (1.0, style["band_alpha"])):
            band = summary.band(mode=style["band_mode"], k=level)
            plotter = BandPlot(
                as_list(band.x),
                as_list(band.lower),
                as_list(band.upper),
                params=AreaParameter(color=color, alpha=alpha),
            )
            render_plotter(plotter, canvas, backend)

    def _render_ice(
        self, summary: ExplanationSummary, canvas: Canvas, backend: str, style: dict[str, Any]
    ) -> None:
        ice = summary.ice_curves()
        base = Color.from_name(style["ice_color"])
        threshold = style["ice_threshold"]
        indices = _selected_rows(ice.curves.shape[0], style["max_ice"])
        x = np.asarray(ice.x, dtype=float)
        if style["ice_mode"] == "width":
            self._render_ice_width(ice, base, threshold, indices, x, canvas, backend, style)
            return
        # Opacity mode: draw every selected ICE line as one adaptive-opacity
        # cloud. When ice_alpha is None the opacity scales with the effective
        # line overlap, so techniques whose lines only span a bin (m-ICE) stay
        # as visible as a full ICE overlay.
        plotter = LineCloudPlot(
            ice.curves[indices],
            x=as_list(x),
            mask=ice.weights[indices] >= threshold,
            color=base,
            alpha=style["ice_alpha"],
            min_alpha=style["ice_min_alpha"],
            max_alpha=style["ice_max_alpha"],
            alpha_factor=style["ice_alpha_factor"],
            linewidth=style["ice_linewidth"],
        )
        render_plotter(plotter, canvas, backend)

    def _render_ice_width(
        self,
        ice: Any,
        base: Color,
        threshold: float,
        indices: np.ndarray,
        x: np.ndarray,
        canvas: Canvas,
        backend: str,
        style: dict[str, Any],
    ) -> None:
        alpha = style["ice_alpha"] if style["ice_alpha"] is not None else style["ice_min_alpha"]
        min_width = style["ice_min_width"]
        width_span = style["ice_max_width"] - min_width
        for index in indices:
            weights = ice.weights[index]
            mask = weights >= threshold
            if not mask.any():
                continue
            widths = as_list(min_width + weights[mask] * width_span)
            plotter = WeightedLinePlot(
                as_list(x[mask]),
                as_list(ice.curves[index][mask]),
                widths,
                mode="width",
                params=WeightedWidthLineParameter(color=base, alpha=alpha),
            )
            render_plotter(plotter, canvas, backend)

    def _render_mean(
        self, summary: ExplanationSummary, canvas: Canvas, backend: str, style: dict[str, Any]
    ) -> None:
        curve = summary.pdp_curve()
        color = Color.from_name(style["line_color"])
        if style["reliability_width"]:
            reliability = summary.reliability()
            widths = 0.4 + reliability * style["linewidth"]
            plotter: LinePlot | WeightedLinePlot | SegmentedLine = WeightedLinePlot(
                as_list(curve.x),
                as_list(curve.y),
                as_list(widths),
                mode="width",
                params=WeightedWidthLineParameter(color=color),
            )
        elif style["segmented_mean"]:
            plotter = SegmentedLine(
                bin_segments(summary), LineParameter(color=color, linewidth=style["linewidth"])
            )
        else:
            plotter = LinePlot(
                as_list(curve.x),
                as_list(curve.y),
                LineParameter(color=color, linewidth=style["linewidth"]),
            )
        render_plotter(plotter, canvas, backend)


def _selected_rows(count: int, max_ice: int | None) -> np.ndarray:
    if max_ice is None or count <= max_ice:
        return np.arange(count)
    return np.unique(np.linspace(0, count - 1, max_ice).astype(int))
