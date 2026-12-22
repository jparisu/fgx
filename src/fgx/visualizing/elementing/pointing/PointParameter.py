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


# Plotly pixels per typographic point at matplotlib's default 100 dpi (the
# figure-size mapping of the builders), used to match marker sizes.
_PIXELS_PER_POINT = 100.0 / 72.0

# Matplotlib's default marker edge width (points), used for plotly line symbols.
_LINE_SYMBOL_WIDTH = 1.0


def _marker_to_plotly(marker: str) -> str:
    return _MARKER_MAP.get(marker, marker)


def _plotly_line_symbol(symbol: str, color: Any) -> dict[str, Any] | None:
    """Return the ``marker.line`` a plotly line symbol needs to be visible.

    Plotly draws line symbols (``line-ns``, ``line-ew``, ``x-thin``, ...) with
    the marker outline only, which has no width by default, so a rug of ``|``
    markers would be invisible. Matplotlib strokes them with a 1-point edge.

    Args:
        symbol: The plotly marker symbol.
        color: The plotly marker color(s), reused for the outline; ``None`` keeps
            the plotly default.

    Returns:
        The ``line`` dict for a line symbol, or ``None`` for a filled symbol.
    """
    if not (symbol.startswith("line-") or symbol.endswith("-thin")):
        return None
    line: dict[str, Any] = {"width": _LINE_SYMBOL_WIDTH * _PIXELS_PER_POINT}
    if color is not None:
        line["color"] = color
    return line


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
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` (:class:`Color`), ``size`` (float), ``marker`` (str) and
                ``alpha`` (float).
        """
        return {"color": Color, "size": float, "marker": str, "alpha": float}

    @classmethod
    def aliases(cls) -> dict[str, str]:
        """Map the matplotlib short-hands ``c`` and ``s`` to ``color`` and ``size``.

        Returns:
            The alias to attribute name map.
        """
        return {"c": "color", "s": "size"}

    @classmethod
    def _matplotlib_keys(cls) -> dict[str, str]:
        return {"size": "markersize"}

    def to_plotly(self) -> dict[str, Any]:
        """Return the plotly ``marker`` and ``opacity`` kwargs.

        Matplotlib marker strings become plotly symbols (``'o'`` is ``circle``,
        ``'|'`` is ``line-ns``, ...); other values are passed through. Line
        symbols get an outline in the marker color, without which plotly
        draws them invisible. ``size`` is passed through unchanged.

        Returns:
            The kwargs; unset attributes are omitted.
        """
        marker: dict[str, Any] = {}
        if self.color is not None:
            marker["color"] = self._color_to_plotly(self.color)
        if self.size is not None:
            marker["size"] = self.size
        if self.marker is not None:
            marker["symbol"] = _marker_to_plotly(self.marker)
            line = _plotly_line_symbol(marker["symbol"], marker.get("color"))
            if line is not None:
                marker["line"] = line
        result: dict[str, Any] = {}
        if marker:
            result["marker"] = marker
        if self.alpha is not None:
            result["opacity"] = self.alpha
        return result
