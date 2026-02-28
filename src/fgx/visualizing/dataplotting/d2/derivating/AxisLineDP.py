"""Derived horizontal/vertical 2D line helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2, LineParams


class HorizontalLine_DP2(Line_DP2):
    """Horizontal line segment in 2D.

    Args:
        y: Constant y-value.
        x_min: Start x-value.
        x_max: End x-value.
        params: Line style parameters.
    """

    def __init__(self, y: float, x_min: float, x_max: float, params: LineParams | dict[str, Any]):
        """Create a horizontal line segment."""
        super().__init__(
            x=np.asarray([x_min, x_max], dtype=float),
            y=np.asarray([y, y], dtype=float),
            params=params,
        )


class VerticalLine_DP2(Line_DP2):
    """Vertical line segment in 2D.

    Args:
        x: Constant x-value.
        y_min: Start y-value.
        y_max: End y-value.
        params: Line style parameters.
    """

    def __init__(self, x: float, y_min: float, y_max: float, params: LineParams | dict[str, Any]):
        """Create a vertical line segment."""
        super().__init__(
            x=np.asarray([x, x], dtype=float),
            y=np.asarray([y_min, y_max], dtype=float),
            params=params,
        )
