"""Rug plotter: 1-D samples as tick marks along a baseline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing.elementing import (
    DataPlotter,
    DataPlotterParameter,
    Scatter,
    ScatterParameter,
)
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas

_DEFAULT_RUG = ScatterParameter(marker="|", size=8.0)


class RugPlot(DataPlotter):
    """Render 1-D samples as tick marks at a fixed baseline ``y``."""

    _param_class = ScatterParameter

    def __init__(
        self,
        samples: Sequence[float],
        y: float = 0.0,
        params: ScatterParameter | None = None,
    ) -> None:
        """Store the samples and baseline.

        Args:
            samples: The 1-D values to mark.
            y: Baseline y position for every tick.
            params: Optional styling; the ``|`` marker default is applied when
                unset.
        """
        super().__init__(params)
        self._scatter = Scatter(list(samples), [y] * len(samples))

    def _rug_params(self, params: DataPlotterParameter | dict[str, Any] | None) -> ScatterParameter:
        effective = self._effective_params(params)
        assert isinstance(effective, ScatterParameter)
        return effective.merge_defaults(_DEFAULT_RUG)

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        self._scatter.render_matplotlib(canvas, self._rug_params(params))

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        self._scatter.render_plotly(canvas, self._rug_params(params))
