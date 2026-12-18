"""Styling parameter for width-weighted lines."""

from __future__ import annotations

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter


class WeightedWidthLineParameter(DataPlotterParameter):
    """Visual styling for a polyline with per-segment widths.

    Attributes:
        color: Line color, shared by every segment.
        alpha: Overall opacity in [0, 1].
    """

    def __init__(
        self,
        color: Color | None = None,
        alpha: float | None = None,
    ) -> None:
        self.color = color
        self.alpha = alpha

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` (:class:`Color`) and ``alpha`` (float).
        """
        return {"color": Color, "alpha": float}
