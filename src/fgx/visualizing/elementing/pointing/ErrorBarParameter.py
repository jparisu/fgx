"""Styling parameter for error-bar elements."""

from __future__ import annotations

from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter


class ErrorBarParameter(DataPlotterParameter):
    """Visual styling for error bars.

    Attributes:
        color: Line and marker color.
        linewidth: Width of the error-bar lines.
        capsize: Cap length at the bar ends.
        alpha: Overall opacity in [0, 1].
    """

    def __init__(
        self,
        color: Color | None = None,
        linewidth: float | None = None,
        capsize: float | None = None,
        alpha: float | None = None,
    ) -> None:
        self.color = color
        self.linewidth = linewidth
        self.capsize = capsize
        self.alpha = alpha

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` (:class:`Color`), ``linewidth`` (float), ``capsize`` (float)
                and ``alpha`` (float).
        """
        return {
            "color": Color,
            "linewidth": float,
            "capsize": float,
            "alpha": float,
        }

    @classmethod
    def _matplotlib_keys(cls) -> dict[str, str]:
        return {"linewidth": "elinewidth"}

    def to_plotly(self) -> dict[str, Any]:
        """Return the plotly marker kwargs: ``marker.color`` and ``opacity``.

        The error-bar lines are styled separately, through
        :meth:`plotly_error_style`.

        Returns:
            The kwargs; unset attributes are omitted.
        """
        result: dict[str, Any] = {}
        if self.color is not None:
            result["marker"] = {"color": self._color_to_plotly(self.color)}
        if self.alpha is not None:
            result["opacity"] = self.alpha
        return result

    def plotly_error_style(self) -> dict[str, Any]:
        """Return the shared style for plotly ``error_x`` / ``error_y`` dicts."""
        style: dict[str, Any] = {}
        if self.color is not None:
            style["color"] = self._color_to_plotly(self.color)
        if self.linewidth is not None:
            style["thickness"] = self.linewidth
        if self.capsize is not None:
            style["width"] = self.capsize
        return style
