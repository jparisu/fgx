"""Derived 2D line variant rendered together with a below-area fill."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from fgx.visualizing.dataplotting.d2.primitiving.AreaDP import Area_DP2, AreaParams
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2, LineParams
from fgx.visualizing.dataplotting.DataPlotter import MatplotlibAxes, PlotlyAxes


class LineWithBelowArea_DP2(Line_DP2):
    """2D line rendered together with an area below it.

    The area is drawn first so the line remains visible on top.

    Args:
        x: 1D x-values.
        y: 1D y-values.
        line_params: Style parameters for the line.
        area_params: Style parameters for the area fill.
    """

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        line_params: LineParams | dict[str, Any],
        area_params: AreaParams | dict[str, Any],
    ):
        """Create a line-with-below-area plotter."""
        super().__init__(x=x, y=y, params=line_params)
        self.area = Area_DP2(self.x, self.y, area_params)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render area first and line second to Matplotlib."""
        self._sync_area_label_state()
        self.area._matplotlib_plot(axis)
        super()._matplotlib_plot(axis)

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render area first and line second to Plotly."""
        self._sync_area_label_state()
        self.area._plotly_plot(axis)
        super()._plotly_plot(axis)

    def _sync_area_label_state(self) -> None:
        """Avoid duplicated legend labels when line already has one."""
        if not self._label_active:
            self.area._deactivate_label()
            return

        if self.params.label is not None:
            self.area._deactivate_label()
            return

        self.area._activate_label()
