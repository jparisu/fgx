"""Styling parameter for stacked areas."""

from __future__ import annotations

from collections.abc import Sequence

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter


class StackedAreaParameter(DataPlotterParameter):
    """Visual styling for a set of stacked area bands.

    Attributes:
        colors: One color per band; must match ``len(ys)`` if set.
        alpha: Fill opacity applied to all bands uniformly.
    """

    def __init__(
        self,
        colors: Sequence[Color] | None = None,
        alpha: float | None = None,
    ) -> None:
        self.colors = colors
        self.alpha = alpha

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``colors`` (a sequence of :class:`Color`) and ``alpha`` (float).
        """
        return {"colors": Sequence, "alpha": float}
