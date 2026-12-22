"""Grouped box/violin element: one series per group, colored by series."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.boxing import (
    BoxPlot,
    BoxPlotParameter,
    ViolinPlot,
    ViolinPlotParameter,
)
from fgx.visualizing.elementing.paneling import MatplotlibPanel, PlotlyPanel

_GROUP_WIDTH = 0.8


class GroupedDistribution(DataPlotter):
    """Render grouped box or violin distributions.

    For each group (outer category) a cluster of one box/violin per series is
    drawn side by side, colored by series and sharing a per-series legend. This
    is the multi-series analogue of a single :class:`BoxPlot` / :class:`ViolinPlot`,
    used for example to show, per category, one distribution per class.

    With ``weights`` each cell is a weighted sample. It is drawn through an
    equivalent unweighted sample: the weighted quantiles at ``(k + 0.5) / m``
    for ``k = 0 .. m - 1``, where ``m`` is the Kish effective sample size
    ``(sum w)^2 / sum w^2``. With ``0``/``1`` weights this is exactly the
    subset of samples with weight ``1``.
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
        weights: Sequence[Sequence[Sequence[float]]] | None = None,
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
            weights: Optional non-negative weights with the same shape as
                ``data``. When given, each cell is drawn as its weighted
                distribution; a cell whose weights sum to ``0`` is empty.

        Raises:
            ValueError: If ``kind`` is unsupported, ``data`` does not match the
                ``group_labels`` x ``series_labels`` shape, or ``weights`` does
                not match ``data`` or holds negative or non-finite values.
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
        self.data = data if weights is None else _weighted_data(data, weights)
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
        panel: MatplotlibPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw one box or violin per non-empty ``(group, series)`` cell.

        Group ``i`` is centered at x position ``i`` with its series side by side
        within a width of ``0.8``; the x ticks show the group labels, and a
        per-series color legend is added when ``legend`` is set.

        Args:
            panel: Target matplotlib panel.
            params: Unused; accepted for :class:`DataPlotter` symmetry.
        """
        series_count = max(len(self.series_labels), 1)
        slot = _GROUP_WIDTH / series_count
        for group_index, row in enumerate(self.data):
            for series_index, samples in enumerate(row):
                if len(samples) == 0:
                    continue
                position = group_index + (series_index - (series_count - 1) / 2.0) * slot
                element = self._element(series_index, samples, position, slot * 0.9)
                element.render_matplotlib(panel)
        axes = panel.ax()
        axes.set_xticks(list(range(len(self.group_labels))))
        axes.set_xticklabels(self.group_labels)
        if self._legend:
            self._matplotlib_legend(panel)

    def render_plotly(
        self,
        panel: PlotlyPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw one grouped violin/box trace per series.

        As on matplotlib, group ``i`` sits at x position ``i`` and the x ticks
        show the group labels, so the cell shares a numeric x axis with the
        other cells of its column. Every series is one legend group.

        Args:
            panel: Target plotly panel.
            params: Unused; accepted for :class:`DataPlotter` symmetry.

        Raises:
            ImportError: If plotly is not installed.
        """
        go = require_plotly()
        figure = panel.fig()
        for series_index, series_label in enumerate(self.series_labels):
            x: list[float] = []
            y: list[float] = []
            for group_index in range(len(self.group_labels)):
                samples = self.data[group_index][series_index]
                x.extend([float(group_index)] * len(samples))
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
                # Outline in the series color, as matplotlib ties the violin
                # bars to it; otherwise plotly cycles its colorway per trace.
                "line": {"color": f"rgb({r}, {g}, {b})"},
            }
            if self._alpha is not None:
                trace_kwargs["opacity"] = self._alpha
            if self.kind == "violin":
                # "hard" ends each violin at the data extrema, as matplotlib does.
                trace_kwargs["spanmode"] = "hard"
                if self._show_box is not None:
                    trace_kwargs["box_visible"] = self._show_box
                figure.add_trace(go.Violin(**trace_kwargs))
            else:
                if self._show_outliers is not None:
                    trace_kwargs["boxpoints"] = "outliers" if self._show_outliers else False
                figure.add_trace(go.Box(**trace_kwargs))
        figure.update_layout(**{f"{self.kind}mode": "group"})
        figure.update_xaxes(
            tickmode="array",
            tickvals=list(range(len(self.group_labels))),
            ticktext=list(self.group_labels),
        )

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

    def _matplotlib_legend(self, panel: MatplotlibPanel) -> None:
        from matplotlib.patches import Patch

        handles = [
            Patch(facecolor=color.to_rgba(), label=str(label))
            for label, color in zip(self.series_labels, self._colors, strict=True)
        ]
        panel.ax().legend(handles=handles, loc="upper right", fontsize="x-small", framealpha=0.6)


def _weighted_data(
    data: Sequence[Sequence[Sequence[float]]],
    weights: Sequence[Sequence[Sequence[float]]],
) -> list[list[list[float]]]:
    """Return ``data`` with each cell replaced by its weighted equivalent sample."""
    if len(weights) != len(data) or any(
        len(weight_row) != len(row) for weight_row, row in zip(weights, data, strict=True)
    ):
        raise ValueError("weights must have the same shape as data")
    return [
        [
            _weighted_sample(samples, cell_weights)
            for samples, cell_weights in zip(row, weight_row, strict=True)
        ]
        for row, weight_row in zip(data, weights, strict=True)
    ]


def _weighted_sample(samples: Sequence[float], weights: Sequence[float]) -> list[float]:
    """Return the weighted quantiles of ``samples`` at ``(k + 0.5) / m``.

    ``m`` is the Kish effective sample size ``(sum w)^2 / sum w^2`` (rounded,
    at least ``1``). An empty list is returned when every weight is ``0``.
    """
    values = np.asarray(samples, dtype=float).reshape(-1)
    cell_weights = np.asarray(weights, dtype=float).reshape(-1)
    if values.shape != cell_weights.shape:
        raise ValueError("weights must have the same shape as data")
    if not np.all(np.isfinite(cell_weights)) or np.any(cell_weights < 0.0):
        raise ValueError("weights must be finite and non-negative")
    total = float(cell_weights.sum())
    if total <= 0.0:
        return []
    size = max(1, round(total * total / float(np.sum(cell_weights * cell_weights))))
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(cell_weights[order]) / total
    quantiles = (np.arange(size) + 0.5) / size
    indices = np.minimum(np.searchsorted(cumulative, quantiles, side="left"), values.size - 1)
    return [float(value) for value in values[order][indices]]


def _palette_colors(palette: str, count: int) -> list[Color]:
    return [Color.from_palette(palette, index, max(count, 2)) for index in range(count)]
