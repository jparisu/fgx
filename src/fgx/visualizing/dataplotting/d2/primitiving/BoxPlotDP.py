"""2D box-plot primitive and its style parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes
from fgx.visualizing.dataplotting.DataPlotterParams import Color, DataPlotterParams, LineStyle, ScatterSymbol


@dataclass
class BoxPlotParams(DataPlotterParams):
    """Configuration values for box-plot rendering.

    Attributes:
        color: Main box color.
        alpha: Global opacity.
        linewidth: Box/whisker line width.
        linestyle: Box/whisker line style.
        marker: Flier marker symbol.
        markersize: Flier marker size.
        width: Box width.
        notch: If ``True``, draw notched box.
        showfliers: If ``True``, render outliers.
        orientation: ``"vertical"``/``"v"`` or ``"horizontal"``/``"h"``.
        zorder: Drawing order (Matplotlib) / trace order hint (Plotly).
        label: Legend label.
    """

    color: Color | None = None
    alpha: float | None = None
    linewidth: float | None = None
    linestyle: LineStyle | None = None
    marker: ScatterSymbol | None = None
    markersize: float | None = None
    width: float | None = None
    notch: bool | None = None
    showfliers: bool | None = None
    orientation: str | None = None
    zorder: int | None = None
    label: str | None = None

    @classmethod
    def aliases(cls) -> dict[str, str]:
        """Return accepted aliases for box-plot parameter keys."""
        return {
            "opacity": "alpha",
            "style": "linestyle",
            "box_width": "width",
        }


class BoxPlot_DP2(DataPlotter):
    """1D box-plot primitive rendered in Matplotlib and Plotly.

    Args:
        values: 1D sample values.
        params: ``BoxPlotParams`` instance or dict that can be converted to one.
    """

    def __init__(self, values: NDArray[np.floating], params: BoxPlotParams | dict[str, Any]):
        """Create a box-plot primitive from values and style parameters."""
        self.values = as_1d(values)
        if isinstance(params, dict):
            self.params = BoxPlotParams.from_dict(params)
        else:
            self.params = replace(params)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render this box plot to Matplotlib."""
        artists = axis.ax.boxplot(self.values, patch_artist=True, **self.mpl_boxplot_kwargs(self.params))
        self._apply_mpl_style(artists, self.params, include_label=self._label_active)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render this box plot to Plotly."""
        axis.add_trace(go.Box(**self.plotly_box_kwargs(self.values, self.params, include_label=self._label_active)))

    @classmethod
    def mpl_boxplot_kwargs(cls, params: BoxPlotParams) -> dict[str, Any]:
        """Translate ``BoxPlotParams`` to Matplotlib ``boxplot`` keyword arguments."""
        kwargs: dict[str, Any] = {}
        if params.width is not None:
            kwargs["widths"] = params.width
        if params.notch is not None:
            kwargs["notch"] = params.notch
        if params.showfliers is not None:
            kwargs["showfliers"] = params.showfliers
        if params.orientation is not None:
            kwargs["vert"] = not cls._is_horizontal(params.orientation)
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        return kwargs

    @classmethod
    def plotly_box_kwargs(
        cls, values: NDArray[np.floating], params: BoxPlotParams, include_label: bool = True
    ) -> dict[str, Any]:
        """Translate ``BoxPlotParams`` to Plotly ``go.Box`` keyword arguments.

        Args:
            values: Source box-plot values.
            params: Source style parameters.
            include_label: If ``True``, include legend ``name`` when available.
        """
        horizontal = cls._is_horizontal(params.orientation)
        kwargs: dict[str, Any] = {"x" if horizontal else "y": values}

        line_cfg: dict[str, Any] = {}
        if params.color is not None:
            line_cfg["color"] = params.color.to_plotly()
            kwargs["fillcolor"] = params.color.to_plotly()
        if params.linewidth is not None:
            line_cfg["width"] = params.linewidth
        if line_cfg:
            kwargs["line"] = line_cfg

        marker_cfg: dict[str, Any] = {}
        if params.marker is not None:
            marker_cfg["symbol"] = params.marker.to_plotly()
        if params.markersize is not None:
            marker_cfg["size"] = params.markersize
        if params.color is not None:
            marker_cfg["color"] = params.color.to_plotly()
        if marker_cfg:
            kwargs["marker"] = marker_cfg

        if params.alpha is not None:
            kwargs["opacity"] = params.alpha
        if params.width is not None:
            kwargs["width"] = params.width
        if params.notch is not None:
            kwargs["notched"] = params.notch
        if params.showfliers is not None:
            kwargs["boxpoints"] = "outliers" if params.showfliers else False
        if params.orientation is not None:
            kwargs["orientation"] = "h" if horizontal else "v"
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        if include_label and params.label is not None:
            kwargs["name"] = params.label
        return kwargs

    @staticmethod
    def _apply_mpl_style(artists: dict[str, Any], params: BoxPlotParams, include_label: bool = True) -> None:
        """Apply style values to Matplotlib box-plot artists.

        Args:
            artists: Matplotlib artists returned by ``boxplot``.
            params: Source style parameters.
            include_label: If ``True``, set label on box artists when available.
        """
        color = params.color.to_matplotlib() if params.color is not None else None

        for box in artists.get("boxes", []):
            if color is not None:
                box.set_facecolor(color)
                box.set_edgecolor(color)
            if params.alpha is not None:
                box.set_alpha(params.alpha)
            if params.linewidth is not None:
                box.set_linewidth(params.linewidth)
            if params.linestyle is not None:
                box.set_linestyle(params.linestyle.to_matplotlib())
            if include_label and params.label is not None:
                box.set_label(params.label)

        for key in ("whiskers", "caps", "medians"):
            for artist in artists.get(key, []):
                if color is not None:
                    artist.set_color(color)
                if params.linewidth is not None:
                    artist.set_linewidth(params.linewidth)
                if params.linestyle is not None:
                    artist.set_linestyle(params.linestyle.to_matplotlib())
                if params.alpha is not None:
                    artist.set_alpha(params.alpha)

        for flier in artists.get("fliers", []):
            if params.marker is not None:
                flier.set_marker(params.marker.to_matplotlib())
            if params.markersize is not None:
                flier.set_markersize(params.markersize)
            if color is not None:
                flier.set_markerfacecolor(color)
                flier.set_markeredgecolor(color)

    @staticmethod
    def _is_horizontal(orientation: str | None) -> bool:
        """Return whether an orientation token encodes horizontal layout."""
        if orientation is None:
            return False
        return orientation.lower().startswith("h")
