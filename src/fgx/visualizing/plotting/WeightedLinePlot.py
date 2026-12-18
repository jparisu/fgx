"""Weighted-curve plotter (per-item opacity or width)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fgx.visualizing.elementing import (
    DataPlotter,
    DataPlotterParameter,
    WeightedOpacityLine,
    WeightedOpacityLineParameter,
    WeightedWidthLine,
    WeightedWidthLineParameter,
)
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas


class WeightedLinePlot(DataPlotter):
    """Render a curve whose per-segment opacity or width follows a weight array.

    ``weights`` may be given per point (``len(x)``) or per segment
    (``len(x) - 1``). Per-point weights are reduced to per-segment values by
    averaging adjacent points.
    """

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        weights: Sequence[float],
        mode: str = "opacity",
        params: DataPlotterParameter | None = None,
    ) -> None:
        """Store the curve, weights, mode, and optional styling.

        Args:
            x: Curve x values.
            y: Curve y values.
            weights: Per-point or per-segment weights.
            mode: ``"opacity"`` (default) or ``"width"``.
            params: Optional default styling for the chosen mode.

        Raises:
            ValueError: If ``mode`` is unknown or the weights length is invalid.
        """
        super().__init__(params)
        if mode not in ("opacity", "width"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        segment_weights = self._to_segment_weights(weights, len(x))
        self._mode = mode
        if mode == "opacity":
            self._param_class = WeightedOpacityLineParameter
            self._line: WeightedOpacityLine | WeightedWidthLine = WeightedOpacityLine(
                x, y, segment_weights
            )
        else:
            self._param_class = WeightedWidthLineParameter
            self._line = WeightedWidthLine(x, y, segment_weights)

    @staticmethod
    def _to_segment_weights(weights: Sequence[float], x_length: int) -> list[float]:
        values = np.asarray(weights, dtype=float)
        if values.size == x_length - 1:
            return list(values)
        if values.size == x_length:
            return list((values[:-1] + values[1:]) / 2.0)
        raise ValueError("weights must have length len(x) or len(x) - 1")

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the curve with a per-segment opacity or width (see ``mode``).

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling of the mode (a
                :class:`WeightedOpacityLineParameter` or
                :class:`WeightedWidthLineParameter`, or a dict of its attributes)
                overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        self._line.render_matplotlib(canvas, self._effective_params(params))

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the curve with a per-segment opacity or width (see ``mode``).

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling of the mode (a
                :class:`WeightedOpacityLineParameter` or
                :class:`WeightedWidthLineParameter`, or a dict of its attributes)
                overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        self._line.render_plotly(canvas, self._effective_params(params))
