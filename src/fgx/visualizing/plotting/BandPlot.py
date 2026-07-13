"""Band plotter: a filled envelope with an optional center curve."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing.elementing import (
    Area,
    AreaParameter,
    DataPlotter,
    DataPlotterParameter,
    Line,
    LineParameter,
)
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas


class BandPlot(DataPlotter):
    """Render a lower/upper envelope as an ``Area`` plus an optional center ``Line``."""

    _param_class = AreaParameter

    def __init__(
        self,
        x: Sequence[float],
        lower: Sequence[float],
        upper: Sequence[float],
        center: Sequence[float] | None = None,
        params: AreaParameter | None = None,
        center_params: LineParameter | None = None,
    ) -> None:
        """Store the envelope, optional center curve, and styling.

        Args:
            x: Shared x values.
            lower: Lower envelope.
            upper: Upper envelope.
            center: Optional center curve drawn on top of the band.
            params: Optional band (area) styling.
            center_params: Optional center-line styling.
        """
        super().__init__(params)
        self._area = Area(x, list(upper), list(lower))
        self._center = Line(x, list(center)) if center is not None else None
        self._center_params = center_params

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        self._area.render_matplotlib(canvas, self._effective_params(params))
        if self._center is not None:
            self._center.render_matplotlib(canvas, self._center_params)

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        self._area.render_plotly(canvas, self._effective_params(params))
        if self._center is not None:
            self._center.render_plotly(canvas, self._center_params)
