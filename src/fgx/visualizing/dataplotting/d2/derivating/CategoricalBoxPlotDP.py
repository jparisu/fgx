"""Derived categorical box-plot primitive with one box per category."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d
from fgx.visualizing.dataplotting.d2.primitiving.BoxPlotDP import BoxPlot_DP2, BoxPlotParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class CategoricalBoxPlot_DP2(DataPlotter):
    """Box-plot renderer for category-indexed value groups.

    Args:
        categories: Ordered category labels for the x-axis.
        values: Sequence of value arrays, one array per category.
        params: ``BoxPlotParams`` instance or dict that can be converted to one.
        widths: Optional box width per category.
    """

    def __init__(
        self,
        categories: Sequence[Any],
        values: Sequence[NDArray[np.floating]],
        params: BoxPlotParams | dict[str, Any],
        widths: Sequence[float] | None = None,
    ) -> None:
        """Create a categorical box-plot primitive."""
        if len(categories) == 0:
            raise ValueError("CategoricalBoxPlot_DP2: at least one category is required")

        if len(values) != len(categories):
            raise ValueError(
                "CategoricalBoxPlot_DP2: values length must match categories length; "
                f"got {len(values)} vs {len(categories)}"
            )

        self.categories = [str(category) for category in categories]
        self.values = [as_1d(series).astype(float, copy=False) for series in values]

        if isinstance(params, dict):
            self.params = BoxPlotParams.from_dict(params)
        else:
            self.params = params.copy()

        self.widths = self._normalize_widths(widths, count=len(self.categories))

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render categorical box plots to Matplotlib."""
        positions = np.arange(len(self.categories), dtype=float)

        kwargs = BoxPlot_DP2.mpl_boxplot_kwargs(self.params)
        kwargs["positions"] = positions
        kwargs["patch_artist"] = True
        kwargs["widths"] = self.widths

        artists = axis.ax.boxplot(self.values, **kwargs)
        BoxPlot_DP2._apply_mpl_style(artists, self.params, include_label=self._label_active)

        axis.ax.set_xticks(positions)
        axis.ax.set_xticklabels(self.categories)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render categorical box plots to Plotly."""
        show_label = bool(self._label_active and self.params.label is not None)
        for idx, (category, series) in enumerate(zip(self.categories, self.values)):
            kwargs = BoxPlot_DP2.plotly_box_kwargs(series, self.params, include_label=False)
            kwargs["x"] = [category for _ in range(series.shape[0])]
            kwargs["y"] = series.tolist()
            kwargs["orientation"] = "v"
            kwargs["showlegend"] = False
            if show_label and idx == 0:
                kwargs["name"] = self.params.label
                kwargs["showlegend"] = True
            axis.add_trace(go.Box(**kwargs))

    @staticmethod
    def _normalize_widths(widths: Sequence[float] | None, count: int) -> list[float]:
        """Normalize optional widths to a positive per-category list."""
        if widths is None:
            return [0.6 for _ in range(count)]

        if len(widths) != count:
            raise ValueError(f"CategoricalBoxPlot_DP2: expected {count} width values, got {len(widths)}")

        normalized = [float(width) for width in widths]
        if any(width <= 0.0 for width in normalized):
            raise ValueError("CategoricalBoxPlot_DP2: every width must be > 0")

        return normalized
