"""Styling parameter for connected lines."""

from __future__ import annotations

from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter

_DASH_MAP = {"-": "solid", "--": "dash", ":": "dot", "-.": "dashdot"}


class LineParameter(DataPlotterParameter):
    """Visual styling for a polyline.

    Attributes:
        color: Line color.
        linewidth: Line width in points.
        linestyle: Matplotlib line-style string (e.g. ``'-'``, ``'--'``);
            mapped to the plotly ``dash`` equivalent.
        alpha: Overall opacity in [0, 1].
    """

    def __init__(
        self,
        color: Color | None = None,
        linewidth: float | None = None,
        linestyle: str | None = None,
        alpha: float | None = None,
    ) -> None:
        self.color = color
        self.linewidth = linewidth
        self.linestyle = linestyle
        self.alpha = alpha

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` (:class:`Color`), ``linewidth`` (float), ``linestyle`` (str)
                and ``alpha`` (float).
        """
        return {
            "color": Color,
            "linewidth": float,
            "linestyle": str,
            "alpha": float,
        }

    def to_plotly(self) -> dict[str, Any]:
        """Return the plotly ``line`` and ``opacity`` kwargs.

        The matplotlib line styles ``'-'``, ``'--'``, ``':'`` and ``'-.'``
        become the plotly dashes ``solid``, ``dash``, ``dot`` and ``dashdot``;
        any other ``linestyle`` is passed through as a plotly dash name.

        Returns:
            The kwargs; unset attributes are omitted.
        """
        line: dict[str, Any] = {}
        if self.color is not None:
            line["color"] = self._color_to_plotly(self.color)
        if self.linewidth is not None:
            line["width"] = self.linewidth
        if self.linestyle is not None:
            line["dash"] = _DASH_MAP.get(self.linestyle, self.linestyle)
        result: dict[str, Any] = {}
        if line:
            result["line"] = line
        if self.alpha is not None:
            result["opacity"] = self.alpha
        return result
