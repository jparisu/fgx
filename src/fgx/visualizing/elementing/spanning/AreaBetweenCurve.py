"""Filled-area element between two named curves."""

from __future__ import annotations

from collections.abc import Sequence

from fgx.visualizing.elementing.spanning.Area import Area
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter


class AreaBetweenCurve(Area):
    """Fill the area between two named curves over a shared x axis.

    Semantically equivalent to :class:`Area`, but named for the two-series use
    case.
    """

    def __init__(
        self,
        x: Sequence[float],
        y1: Sequence[float],
        y2: Sequence[float],
        params: AreaParameter | None = None,
    ) -> None:
        """Store the two boundary curves and delegate to :class:`Area`.

        Args:
            x: Shared x coordinates.
            y1: First boundary curve.
            y2: Second boundary curve.
            params: Optional default styling.

        Raises:
            ValueError: If ``x``, ``y1`` and ``y2`` do not all share one length.
        """
        super().__init__(x, y1, y2, params)
