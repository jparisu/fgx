"""Styling parameter for opacity-weighted lines."""

from __future__ import annotations

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter


class WeightedOpacityLineParameter(DataPlotterParameter):
    """Visual styling for a polyline with per-segment opacity.

    Attributes:
        color: Base line color; per-segment opacity is applied on top of it.
        linewidth: Line width in points, shared by every segment.
    """

    def __init__(
        self,
        color: Color | None = None,
        linewidth: float | None = None,
    ) -> None:
        self.color = color
        self.linewidth = linewidth

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` (:class:`Color`) and ``linewidth`` (float).
        """
        return {"color": Color, "linewidth": float}
