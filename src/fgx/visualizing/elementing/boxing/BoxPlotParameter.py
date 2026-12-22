"""Styling parameter for box plots."""

from __future__ import annotations

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter


class BoxPlotParameter(DataPlotterParameter):
    """Visual styling for a box-and-whisker plot.

    Attributes:
        color: Box fill color.
        alpha: Box opacity in [0, 1].
        show_outliers: Whether to render individual outlier points.
    """

    def __init__(
        self,
        color: Color | None = None,
        alpha: float | None = None,
        show_outliers: bool | None = None,
    ) -> None:
        self.color = color
        self.alpha = alpha
        self.show_outliers = show_outliers

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` (:class:`Color`), ``alpha`` (float) and ``show_outliers``
                (bool).
        """
        return {"color": Color, "alpha": float, "show_outliers": bool}
