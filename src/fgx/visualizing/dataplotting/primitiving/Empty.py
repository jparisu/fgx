"""No-op plotter primitive."""

from __future__ import annotations

from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes


class DP_Empty(DataPlotter):
    """An empty plotter that draws nothing."""

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Perform no Matplotlib rendering.

        Args:
            axis: Target Matplotlib axis wrapper.
        """
        return None

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Perform no Plotly rendering.

        Args:
            axis: Target Plotly axis wrapper.
        """
        return None
