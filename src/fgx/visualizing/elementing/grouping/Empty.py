"""No-op placeholder element."""

from __future__ import annotations

from typing import Any

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas


class Empty(DataPlotter):
    """A placeholder element that holds no data and renders nothing.

    Useful in collections or conditional rendering paths where an element is
    required but nothing should be drawn.
    """

    def __init__(self) -> None:
        """Initialize the empty element."""
        super().__init__(None)

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Render nothing."""

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Render nothing."""
