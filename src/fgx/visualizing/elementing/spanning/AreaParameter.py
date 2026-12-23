"""Styling parameter for filled areas."""

from __future__ import annotations

from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter


class AreaParameter(DataPlotterParameter):
    """Visual styling for a filled area.

    Attributes:
        color: Fill color.
        alpha: Fill opacity in [0, 1].
        edge_color: Boundary line color; ``None`` means no visible edge.
        edge_width: Boundary line width.
    """

    def __init__(
        self,
        color: Color | None = None,
        alpha: float | None = None,
        edge_color: Color | None = None,
        edge_width: float | None = None,
    ) -> None:
        self.color = color
        self.alpha = alpha
        self.edge_color = edge_color
        self.edge_width = edge_width

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` and ``edge_color`` (:class:`Color`), ``alpha`` (float) and
                ``edge_width`` (float).
        """
        return {
            "color": Color,
            "alpha": float,
            "edge_color": Color,
            "edge_width": float,
        }

    @classmethod
    def _matplotlib_keys(cls) -> dict[str, str]:
        return {"color": "facecolor", "edge_color": "edgecolor", "edge_width": "linewidth"}

    def plotly_fillcolor(self) -> str | None:
        """Return the fill color as a plotly ``'#RRGGBBAA'`` string, if set."""
        if self.color is None:
            return None
        return self._color_to_plotly(self.color)

    def plotly_edge_line(self) -> dict[str, Any]:
        """Return a plotly ``line`` dict for the area boundary."""
        line: dict[str, Any] = {}
        if self.edge_color is not None:
            line["color"] = self._color_to_plotly(self.edge_color)
        if self.edge_width is not None:
            line["width"] = self.edge_width
        return line
