"""Grouped box/violin plotter: one series per group, colored by series."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import (
    BoxPlot,
    BoxPlotParameter,
    DataPlotter,
    DataPlotterParameter,
    ViolinPlot,
    ViolinPlotParameter,
)
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas

_GROUP_WIDTH = 0.8


class GroupedDistributionPlot(DataPlotter):
    """Render grouped box or violin distributions.

    For each group (outer category) a cluster of one box/violin per series is
    drawn side by side, colored by series and sharing a per-series legend. This
    is the multi-series analogue of a single :class:`BoxPlot` / :class:`ViolinPlot`,
    used for example to show, per category, one distribution per class.
    """

    def __init__(
        self,
        group_labels: Sequence[str],
        series_labels: Sequence[str],
        data: Sequence[Sequence[Sequence[float]]],
        kind: str = "violin",
        colors: Sequence[Color] | None = None,
        alpha: float | None = None,
        palette: str = "tab10",
        show_box: bool | None = None,
        show_outliers: bool | None = None,
        legend: bool = True,
    ) -> None:
        """Build the grouped distribution plot.

        Args:
            group_labels: Outer category labels (x-axis groups).
            series_labels: Series labels within each group (e.g. classes).
            data: ``data[group][series]`` is the 1-D sample list for that cell.
            kind: ``"violin"`` (default) or ``"box"``.
            colors: One color per series; sampled from ``palette`` when omitted.
            alpha: Fill opacity applied to every series.
            palette: Matplotlib colormap used when ``colors`` is omitted.
            show_box: For ``"violin"``, overlay a mini box inside each violin.
            show_outliers: For ``"box"``, render individual outlier points.
            legend: Whether to draw a per-series color legend.

        Raises:
            ValueError: If ``kind`` is unsupported or ``data`` does not match the
                ``group_labels`` x ``series_labels`` shape.
        """
        super().__init__(None)
        if kind not in ("violin", "box"):
            raise ValueError(f"Unsupported kind: {kind!r}")
        if len(data) != len(group_labels):
            raise ValueError("data must have one row per group label")
        if any(len(row) != len(series_labels) for row in data):
            raise ValueError("each data row must have one entry per series label")
        self._param_class = ViolinPlotParameter if kind == "violin" else BoxPlotParameter
        self.group_labels = list(group_labels)
        self.series_labels = list(series_labels)
        self.data = data
        self.kind = kind
        self._alpha = alpha
        self._show_box = show_box
        self._show_outliers = show_outliers
        self._legend = legend
        self._colors = (
            list(colors) if colors is not None else _palette_colors(palette, len(series_labels))
        )

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        series_count = max(len(self.series_labels), 1)
        slot = _GROUP_WIDTH / series_count
        for group_index, row in enumerate(self.data):
            for series_index, samples in enumerate(row):
                if len(samples) == 0:
                    continue
                position = group_index + (series_index - (series_count - 1) / 2.0) * slot
                element = self._element(series_index, samples, position, slot * 0.9)
                element.render_matplotlib(canvas)
        axes = canvas.ax()
        axes.set_xticks(list(range(len(self.group_labels))))
        axes.set_xticklabels(self.group_labels)
        if self._legend:
            self._matplotlib_legend(canvas)

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        figure = canvas.fig()
        for series_index, series_label in enumerate(self.series_labels):
            x: list[str] = []
            y: list[float] = []
            for group_index, group_label in enumerate(self.group_labels):
                samples = self.data[group_index][series_index]
                x.extend([group_label] * len(samples))
                y.extend(float(value) for value in samples)
            color = self._colors[series_index]
            r, g, b, a = color.to_rgba255()
            trace_kwargs: dict[str, Any] = {
                "x": x,
                "y": y,
                "name": series_label,
                "legendgroup": series_label,
                "showlegend": self._legend,
                "fillcolor": f"rgba({r}, {g}, {b}, {a / 255.0:.3f})",
            }
            if self._alpha is not None:
                trace_kwargs["opacity"] = self._alpha
            if self.kind == "violin":
                if self._show_box is not None:
                    trace_kwargs["box_visible"] = self._show_box
                figure.add_trace(go.Violin(**trace_kwargs))
            else:
                if self._show_outliers is not None:
                    trace_kwargs["boxpoints"] = "outliers" if self._show_outliers else False
                figure.add_trace(go.Box(**trace_kwargs))
        figure.update_layout(**{f"{self.kind}mode": "group"})

    def _element(
        self, series_index: int, samples: Sequence[float], position: float, width: float
    ) -> DataPlotter:
        color = self._colors[series_index]
        if self.kind == "violin":
            return ViolinPlot(
                samples,
                params=ViolinPlotParameter(color=color, alpha=self._alpha, show_box=self._show_box),
                position=position,
                width=width,
            )
        return BoxPlot(
            samples,
            params=BoxPlotParameter(
                color=color, alpha=self._alpha, show_outliers=self._show_outliers
            ),
            position=position,
            width=width,
        )

    def _matplotlib_legend(self, canvas: MatplotlibCanvas) -> None:
        from matplotlib.patches import Patch

        handles = [
            Patch(facecolor=color.to_rgba(), label=str(label))
            for label, color in zip(self.series_labels, self._colors, strict=True)
        ]
        canvas.ax().legend(handles=handles, loc="upper right", fontsize="x-small", framealpha=0.6)


def _palette_colors(palette: str, count: int) -> list[Color]:
    return [Color.from_palette(palette, index, max(count, 2)) for index in range(count)]
