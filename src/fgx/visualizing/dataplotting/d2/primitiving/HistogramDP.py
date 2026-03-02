"""2D histogram plotter primitive and its style parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes
from fgx.visualizing.dataplotting.DataPlotterParams import Color, DataPlotterParams, LineStyle


@dataclass
class HistogramParams(DataPlotterParams):
    """Configuration values for histogram rendering.

    Attributes:
        bins: Number of bins.
        color: Bar color.
        alpha: Global opacity.
        linewidth: Bar border line width.
        linestyle: Bar border line style.
        density: If ``True``, normalize to density.
        cumulative: If ``True``, accumulate counts.
        orientation: ``"vertical"``/``"v"`` or ``"horizontal"``/``"h"``.
        zorder: Drawing order (Matplotlib) / trace order hint (Plotly).
        label: Legend label.
    """

    bins: int | None = None
    color: Color | None = None
    alpha: float | None = None
    linewidth: float | None = None
    linestyle: LineStyle | None = None
    density: bool | None = None
    cumulative: bool | None = None
    orientation: str | None = None
    zorder: int | None = None
    label: str | None = None

    @classmethod
    def aliases(cls) -> dict[str, str]:
        """Return accepted aliases for histogram parameter keys."""
        return {
            "opacity": "alpha",
            "style": "linestyle",
        }


class Histogram_DP2(DataPlotter):
    """1D histogram plotter rendered in Matplotlib and Plotly.

    Args:
        values: 1D sample values.
        params: ``HistogramParams`` instance or dict that can be converted to one.
    """

    def __init__(self, values: NDArray[np.floating], params: HistogramParams | dict[str, Any]):
        """Create a histogram plotter from values and style parameters."""
        self.values = as_1d(values)
        if isinstance(params, dict):
            self.params = HistogramParams.from_dict(params)
        else:
            self.params = replace(params)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render this histogram to Matplotlib."""
        axis.ax.hist(self.values, **self.mpl_hist_kwargs(self.params, include_label=self._label_active))

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render this histogram to Plotly."""
        axis.add_trace(
            go.Histogram(**self.plotly_hist_kwargs(self.values, self.params, include_label=self._label_active))
        )

    @classmethod
    def mpl_hist_kwargs(cls, params: HistogramParams, include_label: bool = True) -> dict[str, Any]:
        """Translate ``HistogramParams`` to Matplotlib ``hist`` keyword arguments.

        Args:
            params: Source style parameters.
            include_label: If ``True``, include ``label`` key when available.
        """
        kwargs: dict[str, Any] = {}
        if params.bins is not None:
            kwargs["bins"] = params.bins
        if params.color is not None:
            kwargs["color"] = params.color.to_matplotlib()
        if params.alpha is not None:
            kwargs["alpha"] = params.alpha
        if params.linewidth is not None:
            kwargs["linewidth"] = params.linewidth
        if params.linestyle is not None:
            kwargs["linestyle"] = params.linestyle.to_matplotlib()
        if params.density is not None:
            kwargs["density"] = params.density
        if params.cumulative is not None:
            kwargs["cumulative"] = params.cumulative
        if params.orientation is not None:
            kwargs["orientation"] = cls._mpl_orientation(params.orientation)
        if params.zorder is not None:
            kwargs["zorder"] = params.zorder
        if include_label and params.label is not None:
            kwargs["label"] = params.label
        return kwargs

    @classmethod
    def plotly_hist_kwargs(
        cls, values: NDArray[np.floating], params: HistogramParams, include_label: bool = True
    ) -> dict[str, Any]:
        """Translate ``HistogramParams`` to Plotly ``go.Histogram`` keyword arguments.

        Args:
            values: Source histogram values.
            params: Source style parameters.
            include_label: If ``True``, include legend ``name`` when available.
        """
        horizontal = cls._is_horizontal(params.orientation)
        kwargs: dict[str, Any] = {"y" if horizontal else "x": values}

        if params.bins is not None:
            kwargs["nbinsy" if horizontal else "nbinsx"] = params.bins

        marker_cfg: dict[str, Any] = {}
        if params.color is not None:
            marker_cfg["color"] = params.color.to_plotly()
        if params.linewidth is not None or params.color is not None:
            line_cfg: dict[str, Any] = {}
            if params.linewidth is not None:
                line_cfg["width"] = params.linewidth
            if params.color is not None:
                line_cfg["color"] = params.color.to_plotly()
            marker_cfg["line"] = line_cfg
        if marker_cfg:
            kwargs["marker"] = marker_cfg

        if params.alpha is not None:
            kwargs["opacity"] = params.alpha
        if params.density:
            kwargs["histnorm"] = "probability density"
        if params.cumulative:
            kwargs["cumulative"] = {"enabled": True}
        if params.orientation is not None:
            kwargs["orientation"] = "h" if horizontal else "v"
        if include_label and params.label is not None:
            kwargs["name"] = params.label

        return kwargs

    @staticmethod
    def _is_horizontal(orientation: str | None) -> bool:
        """Return whether an orientation token encodes horizontal layout."""
        if orientation is None:
            return False
        return orientation.lower().startswith("h")

    @classmethod
    def _mpl_orientation(cls, orientation: str) -> str:
        """Convert orientation token to Matplotlib orientation value."""
        return "horizontal" if cls._is_horizontal(orientation) else "vertical"
