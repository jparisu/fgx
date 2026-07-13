"""Styling parameter for point markers."""

from __future__ import annotations

from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter

# Map common matplotlib marker strings to plotly symbol names. Unknown values
# are passed through unchanged (assumed to already be plotly symbols).
_MARKER_MAP = {
    "o": "circle",
    ".": "circle",
    "s": "square",
    "^": "triangle-up",
    "v": "triangle-down",
    "<": "triangle-left",
    ">": "triangle-right",
    "D": "diamond",
    "d": "diamond",
    "x": "x",
    "+": "cross",
    "*": "star",
    "|": "line-ns",
    "_": "line-ew",
}


def _marker_to_plotly(marker: str) -> str:
    return _MARKER_MAP.get(marker, marker)


class PointParameter(DataPlotterParameter):
    """Visual styling for a single marker.

    Attributes:
        color: Marker fill color.
        size: Marker size in points.
        marker: Marker shape (matplotlib marker string or plotly symbol name).
        alpha: Overall opacity in [0, 1].
    """

    def __init__(
        self,
        color: Color | None = None,
        size: float | None = None,
        marker: str | None = None,
        alpha: float | None = None,
    ) -> None:
        self.color = color
        self.size = size
        self.marker = marker
        self.alpha = alpha

    @classmethod
    def attributes(cls) -> dict[str, type]:
        return {"color": Color, "size": float, "marker": str, "alpha": float}

    @classmethod
    def aliases(cls) -> dict[str, str]:
        return {"c": "color", "s": "size"}

    @classmethod
    def _matplotlib_keys(cls) -> dict[str, str]:
        return {"size": "markersize"}

    def to_plotly(self) -> dict[str, Any]:
        marker: dict[str, Any] = {}
        if self.color is not None:
            marker["color"] = self._color_to_plotly(self.color)
        if self.size is not None:
            marker["size"] = self.size
        if self.marker is not None:
            marker["symbol"] = _marker_to_plotly(self.marker)
        result: dict[str, Any] = {}
        if marker:
            result["marker"] = marker
        if self.alpha is not None:
            result["opacity"] = self.alpha
        return result
