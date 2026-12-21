"""Shared base for PDP / m-PDP / l-PDP expectation techniques."""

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
    and kernel locality yields local faint lines. A clipped line is split into
    its contiguous runs, so it never jumps over a region where it is clipped
    (e.g. the far side of a cyclic feature).

    Where no instance supports a feature value, the mean (and band) is NaN and
    drawn as a gap. A categorical feature is drawn at positions
    ``0 .. gamma - 1`` with the mean also marked by points, and a single-point
    m-PDP bin is marked by a point so it stays visible.
    """

    def __init__(self, locality: str, ice_color: str, line_color: str, band_color: str) -> None:
        """Store the locality and the palette.

        Args:
            locality: Name of the locality whose weights select the ICE lines.
            ice_color: Color of the ICE lines.
            line_color: Color of the mean curve.
            band_color: Color of the uncertainty band.
        """
        self._locality = locality
        self._ice_color = ice_color
        self._line_color = line_color
        self._band_color = band_color

    def locality_name(self) -> str | None:
        """Return the locality of the technique.

        Returns:
            The locality name given at construction.
        """
        return self._locality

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
            # Categorical feature: also mark the mean at every category.
            "categorical_markers": True,
            # Marker area (points^2) of the categorical and single-point means.
            "marker_size": 36.0,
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
        """Draw the optional data points, band and ICE lines, then the mean curve.

        Args:
            request: The cell's summary (or summary source) and raw data.
            canvas: Target cell canvas.
            backend: ``"matplotlib"`` or ``"plotly"``.
            params: Optional overrides of :meth:`default_params`.

        Raises:
            ValueError: If the request carries no summary, or the backend is
                not supported.
        """
        summary = self._summary(request)
        style = merge_params(self.default_params(), params)
        x = feature_positions(summary)
        if style["show_points"] and request.raw_x is not None and request.raw_y is not None:
            self._render_points(request.raw_x, request.raw_y, canvas, backend, style)
        if style["show_band"]:
            self._render_band(summary, x, canvas, backend, style)
        if style["show_ice"]:
            self._render_ice(summary, x, canvas, backend, style)
        self._render_mean(summary, x, canvas, backend, style)
        self._render_markers(summary, x, canvas, backend, style)

    def _summary(self, request: RenderRequest) -> ExplanationSummary1D:
        if request.summary is not None:
            return request.summary
        if request.source is not None:
            return request.source.summary(self._locality)
        raise ValueError(f"{type(self).__name__} requires an explanation summary")

    @staticmethod
    def _render_points(
        raw_x: np.ndarray, raw_y: np.ndarray, canvas: Canvas, backend: str, style: dict[str, Any]
    ) -> None:
        render_plotter(
            ScatterPlot(
                list(raw_x),
                list(raw_y),
                ScatterParameter(
                    color=Color.from_name(style["point_color"]),
                    alpha=style["point_alpha"],
                    size=style["point_size"],
                ),
            ),
            canvas,
            backend,
        )

    @staticmethod
    def _render_band(
        summary: ExplanationSummary1D,
        x: np.ndarray,
        canvas: Canvas,
        backend: str,
        style: dict[str, Any],
    ) -> None:
        color = Color.from_name(style["band_color"])
        for level, alpha in ((2.0, style["band_alpha"] * 0.5), (1.0, style["band_alpha"])):
            band = summary.band(mode=style["band_mode"], k=level)
            plotter = BandPlot(
                as_list(x),
                as_list(band.lower),
                as_list(band.upper),
                params=AreaParameter(color=color, alpha=alpha),
            )
            render_plotter(plotter, canvas, backend)

    @staticmethod
    def _render_ice(
        summary: ExplanationSummary1D,
        x: np.ndarray,
        canvas: Canvas,
        backend: str,
        style: dict[str, Any],
    ) -> None:
        """Draw the selected ICE curves as one bundled cloud.

        Each curve is clipped where its normalized locality weight is below
        ``ice_threshold``; the kept part is split into contiguous runs. In
        ``"opacity"`` mode the cloud's opacity adapts to the line overlap (or is
        ``ice_alpha``); in ``"width"`` mode each point's width grows with its
        weight from ``ice_min_width`` to ``ice_max_width``.
        """
        ice = summary.ice_curves()
        indices = _selected_rows(ice.curves.shape[0], style["max_ice"])
        weights = np.asarray(ice.weights, dtype=float)[indices]
        color = Color.from_name(style["ice_color"])
        mask = weights >= style["ice_threshold"]
        if style["ice_mode"] == "width":
            alpha = style["ice_alpha"] if style["ice_alpha"] is not None else style["ice_min_alpha"]
            span = style["ice_max_width"] - style["ice_min_width"]
            plotter = LineCloudPlot(
                ice.curves[indices],
                x=as_list(x),
                mask=mask,
                color=color,
                alpha=alpha,
                widths=style["ice_min_width"] + weights * span,
            )
        else:
            plotter = LineCloudPlot(
                ice.curves[indices],
                x=as_list(x),
                mask=mask,
                color=color,
                alpha=style["ice_alpha"],
                min_alpha=style["ice_min_alpha"],
                max_alpha=style["ice_max_alpha"],
                alpha_factor=style["ice_alpha_factor"],
                linewidth=style["ice_linewidth"],
            )
        render_plotter(plotter, canvas, backend)

    @staticmethod
    def _render_mean(
        summary: ExplanationSummary1D,
        x: np.ndarray,
        canvas: Canvas,
        backend: str,
        style: dict[str, Any],
    ) -> None:
        y = summary.pdp_curve().y
        color = Color.from_name(style["line_color"])
        if style["reliability_width"]:
            reliability = summary.reliability()
            widths = 0.4 + reliability * style["linewidth"]
            plotter: LinePlot | WeightedLinePlot | SegmentedLine = WeightedLinePlot(
                as_list(x),
                as_list(y),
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
                as_list(x),
                as_list(y),
                LineParameter(color=color, linewidth=style["linewidth"]),
            )
        render_plotter(plotter, canvas, backend)

    @staticmethod
    def _render_markers(
        summary: ExplanationSummary1D,
        x: np.ndarray,
        canvas: Canvas,
        backend: str,
        style: dict[str, Any],
    ) -> None:
        """Mark the mean where a line alone would not show it.

        For a categorical feature every category's mean is marked (when
        ``categorical_markers``); for a segmented (m-PDP) mean, every bin that
        holds a single grid point, whose one-point segment draws no line.
        """
        if summary.feature_kind() is FeatureKind.CATEGORICAL:
            if not style["categorical_markers"]:
                return
            points_x, points_y = x, np.asarray(summary.pdp_curve().y, dtype=float)
        elif style["segmented_mean"] and not style["reliability_width"]:
            points_x, points_y = single_point_segments(bin_segments(summary))
        else:
            return
        render_markers(
            points_x, points_y, Color.from_name(style["line_color"]), style, canvas, backend
        )


def _selected_rows(count: int, max_ice: int | None) -> np.ndarray:
    if max_ice is None or count <= max_ice:
        return np.arange(count)
    return np.unique(np.linspace(0, count - 1, max_ice).astype(int))
