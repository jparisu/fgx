"""Styling parameter for point clouds."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.pointing.PointParameter import (
    _PIXELS_PER_POINT,
    PointParameter,
    _marker_to_plotly,
    _plotly_line_symbol,
)


class ScatterParameter(PointParameter):
    """Visual styling for a cloud of markers.

    Inherits ``color``, ``size``, ``marker`` and ``alpha`` from
    :class:`PointParameter`.

    Additional attributes:
        sizes: Per-point marker sizes; overrides ``size`` if set.
        colors: Per-point colors; overrides ``color`` if set.

    ``size`` and ``sizes`` are marker areas in points squared, as in
    matplotlib's ``Axes.scatter``. Plotly sizes markers by diameter in pixels,
    so :meth:`to_plotly` converts each area to ``sqrt(area) * 100 / 72`` pixels
    (100 dpi), and both backends draw markers of the same size.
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
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` (:class:`Color`), ``size`` (float), ``marker`` (str),
                ``alpha`` (float), ``sizes`` (a sequence of floats) and ``colors``
                (a sequence of :class:`Color`).
        """
        return {
            "color": Color,
            "size": float,
            "marker": str,
            "alpha": float,
            "sizes": Sequence,
            "colors": Sequence,
        }

    def to_matplotlib(self) -> dict[str, Any]:
        """Return the ``Axes.scatter`` kwargs.

        The per-point ``sizes`` and ``colors`` take precedence over ``size`` and
        ``color``. The size becomes ``s`` (a marker area in points squared, as
        ``Axes.scatter`` expects) and per-point colors become ``c``.

        Returns:
            The kwargs; unset attributes are omitted.
        """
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
        """Return the plotly ``marker``/``opacity`` kwargs.

        Marker areas (points squared) become diameters in pixels, and line
        symbols (e.g. the ``|`` rug marker) get a visible outline in the marker
        color.

        Returns:
            The plotly trace kwargs; ``None`` attributes are omitted.
        """
        marker: dict[str, Any] = {}
        if self.sizes is not None:
            marker["size"] = [_area_to_diameter(value) for value in self.sizes]
        elif self.size is not None:
            marker["size"] = _area_to_diameter(self.size)
        if self.colors is not None:
            marker["color"] = [self._color_to_plotly(c) for c in self.colors]
        elif self.color is not None:
            marker["color"] = self._color_to_plotly(self.color)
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


def _area_to_diameter(area: float) -> float:
    """Return the plotly diameter (pixels) of a matplotlib marker area (points squared)."""
    return float(math.sqrt(max(float(area), 0.0)) * _PIXELS_PER_POINT)
