"""Styling parameter for stacked histograms."""

from __future__ import annotations

from collections.abc import Sequence

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter


class StackedHistogramParameter(DataPlotterParameter):
    """Visual styling for a stacked histogram.

    Attributes:
        colors: One color per dataset series; must match ``len(datasets)`` if set.
        alpha: Bar opacity in [0, 1].
        edge_color: Bar border color.
    """

    def __init__(
        self,
        colors: Sequence[Color] | None = None,
        alpha: float | None = None,
        edge_color: Color | None = None,
    ) -> None:
        self.colors = colors
        self.alpha = alpha
        self.edge_color = edge_color

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``colors`` (a sequence of :class:`Color`), ``alpha`` (float) and
                ``edge_color`` (:class:`Color`).
        """
        return {"colors": Sequence, "alpha": float, "edge_color": Color}
