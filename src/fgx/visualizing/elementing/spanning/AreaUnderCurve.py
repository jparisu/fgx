"""Filled-area element under a single curve."""

from __future__ import annotations

from collections.abc import Sequence

from fgx.visualizing.elementing.spanning.Area import Area
from fgx.visualizing.elementing.spanning.AreaParameter import AreaParameter


class AreaUnderCurve(Area):
    """Fill the area between a single curve and a horizontal baseline."""

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        baseline: float = 0.0,
        params: AreaParameter | None = None,
    ) -> None:
        """Store the curve and baseline and delegate to :class:`Area`.

        Args:
            x: Shared x coordinates.
            y: Curve y values.
            baseline: Constant lower boundary; defaults to ``0.0``.
            params: Optional default styling.

        Raises:
            ValueError: If ``x`` and ``y`` differ in length.
        """
        super().__init__(x, y, [baseline] * len(x), params)
        self.baseline = baseline
