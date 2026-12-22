"""Rug element: 1-D samples as tick marks along a baseline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.paneling import MatplotlibPanel, PlotlyPanel
from fgx.visualizing.elementing.pointing.Scatter import Scatter
from fgx.visualizing.elementing.pointing.ScatterParameter import ScatterParameter

_DEFAULT_RUG = ScatterParameter(marker="|", size=8.0)


class Rug(DataPlotter):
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
        panel: MatplotlibPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw one tick mark per sample at the baseline ``y`` with ``Axes.scatter``.

        Unset styling falls back to ``|`` markers of size ``8``.

        Args:
            panel: Target matplotlib panel.
            params: Optional call-site styling (a :class:`ScatterParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        self._scatter.render_matplotlib(panel, self._rug_params(params))

    def render_plotly(
        self,
        panel: PlotlyPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add one tick mark per sample at the baseline ``y`` as a marker trace.

        Unset styling falls back to ``|`` markers of size ``8``.

        Args:
            panel: Target plotly panel.
            params: Optional call-site styling (a :class:`ScatterParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        self._scatter.render_plotly(panel, self._rug_params(params))
