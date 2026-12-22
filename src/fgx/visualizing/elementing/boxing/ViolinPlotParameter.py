"""Styling parameter for violin plots."""

from __future__ import annotations

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter


class ViolinPlotParameter(DataPlotterParameter):
    """Visual styling for a violin plot.

    Attributes:
        color: Violin fill color.
        alpha: Violin opacity in [0, 1].
        show_box: Overlay a box plot inside the violin.
    """

    def __init__(
        self,
        color: Color | None = None,
        alpha: float | None = None,
        show_box: bool | None = None,
    ) -> None:
        self.color = color
        self.alpha = alpha
        self.show_box = show_box

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` (:class:`Color`), ``alpha`` (float) and ``show_box`` (bool).
        """
        return {"color": Color, "alpha": float, "show_box": bool}
