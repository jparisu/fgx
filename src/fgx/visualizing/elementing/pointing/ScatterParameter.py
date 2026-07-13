"""Styling parameter for point clouds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.pointing.PointParameter import PointParameter, _marker_to_plotly


class ScatterParameter(PointParameter):
    """Visual styling for a cloud of markers.

    Inherits ``color``, ``size``, ``marker`` and ``alpha`` from
    :class:`PointParameter`.

    Additional attributes:
        sizes: Per-point marker sizes; overrides ``size`` if set.
        colors: Per-point colors; overrides ``color`` if set.
    """

    def __init__(
        self,
        color: Color | None = None,
        size: float | None = None,
        marker: str | None = None,
        alpha: float | None = None,
        sizes: Sequence[float] | None = None,
        colors: Sequence[Color] | None = None,
    ) -> None:
        super().__init__(color=color, size=size, marker=marker, alpha=alpha)
        self.sizes = sizes
        self.colors = colors

    @classmethod
    def attributes(cls) -> dict[str, type]:
        return {
            "color": Color,
            "size": float,
            "marker": str,
            "alpha": float,
            "sizes": Sequence,
            "colors": Sequence,
        }

    def to_matplotlib(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        size = self.sizes if self.sizes is not None else self.size
        if size is not None:
            result["s"] = size
        if self.colors is not None:
            result["c"] = [self._color_to_matplotlib(c) for c in self.colors]
        elif self.color is not None:
            result["color"] = self._color_to_matplotlib(self.color)
        if self.marker is not None:
            result["marker"] = self.marker
        if self.alpha is not None:
            result["alpha"] = self.alpha
        return result

    def to_plotly(self) -> dict[str, Any]:
        marker: dict[str, Any] = {}
        size = self.sizes if self.sizes is not None else self.size
        if size is not None:
            marker["size"] = size
        if self.colors is not None:
            marker["color"] = [self._color_to_plotly(c) for c in self.colors]
        elif self.color is not None:
            marker["color"] = self._color_to_plotly(self.color)
        if self.marker is not None:
            marker["symbol"] = _marker_to_plotly(self.marker)
        result: dict[str, Any] = {}
        if marker:
            result["marker"] = marker
        if self.alpha is not None:
            result["opacity"] = self.alpha
        return result
