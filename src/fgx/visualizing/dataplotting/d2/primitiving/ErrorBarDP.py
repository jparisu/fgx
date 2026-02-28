"""2D error-bar plotter primitive and its style parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, TypeAlias

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray

from fgx.mathing.vectors import as_1d, check_1d_xy
from fgx.visualizing.dataplotting.d2.primitiving.LineDP import Line_DP2, LineParams
from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes

ErrorInput: TypeAlias = float | NDArray[np.floating[Any]] | None


@dataclass
class ErrorBarParams(LineParams):
    """Configuration values for 2D error-bar rendering.

    Attributes:
        capsize: Error-bar cap size.
        capthick: Error-bar cap thickness.
        elinewidth: Error-bar line thickness.
    """

    capsize: float | None = None
    capthick: float | None = None
    elinewidth: float | None = None


class ErrorBar_DP2(DataPlotter):
    """2D error-bar plotter rendered in Matplotlib and Plotly.

    Args:
        x: 1D x-values.
        y: 1D y-values.
        params: ``ErrorBarParams`` instance or dict that can be converted to one.
        xerr: Symmetric x-error value(s).
        yerr: Symmetric y-error value(s).
    """

    def __init__(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        params: ErrorBarParams | dict[str, Any],
        xerr: ErrorInput = None,
        yerr: ErrorInput = None,
    ):
        """Create a 2D error-bar plotter from values and style parameters."""
        self.x = as_1d(x)
        self.y = as_1d(y)
        check_1d_xy(self.x, self.y, "ErrorBar_DP2")

        self.xerr = self._normalize_error(xerr, self.x.size, "xerr")
        self.yerr = self._normalize_error(yerr, self.y.size, "yerr")

        if isinstance(params, dict):
            self.params = ErrorBarParams.from_dict(params)
        else:
            self.params = replace(params)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render this error-bar series to Matplotlib."""
        axis.ax.errorbar(
            self.x,
            self.y,
            xerr=self.xerr,
            yerr=self.yerr,
            **self.mpl_errorbar_kwargs(self.params, include_label=self._label_active),
        )

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render this error-bar series to Plotly."""
        kwargs = self.plotly_errorbar_kwargs(self.params, self.xerr, self.yerr, include_label=self._label_active)
        axis.add_trace(go.Scatter(x=self.x, y=self.y, **kwargs))

    @classmethod
    def mpl_errorbar_kwargs(cls, params: ErrorBarParams, include_label: bool = True) -> dict[str, Any]:
        """Translate ``ErrorBarParams`` to Matplotlib ``errorbar`` keyword arguments.

        Args:
            params: Source style parameters.
            include_label: If ``True``, include ``label`` key when available.
        """
        kwargs = Line_DP2.mpl_line_kwargs(params, include_label=include_label)
        if params.capsize is not None:
            kwargs["capsize"] = params.capsize
        if params.capthick is not None:
            kwargs["capthick"] = params.capthick
        if params.elinewidth is not None:
            kwargs["elinewidth"] = params.elinewidth
        return kwargs

    @classmethod
    def plotly_errorbar_kwargs(
        cls,
        params: ErrorBarParams,
        xerr: ErrorInput,
        yerr: ErrorInput,
        include_label: bool = True,
    ) -> dict[str, Any]:
        """Translate ``ErrorBarParams`` and errors to Plotly ``go.Scatter`` keyword arguments.

        Args:
            params: Source style parameters.
            xerr: X error values.
            yerr: Y error values.
            include_label: If ``True``, include legend ``name`` when available.
        """
        kwargs = Line_DP2.plotly_line_kwargs(params, include_label=include_label)

        if xerr is not None:
            kwargs["error_x"] = cls._plotly_error_axis_kwargs(params, xerr)
        if yerr is not None:
            kwargs["error_y"] = cls._plotly_error_axis_kwargs(params, yerr)
        return kwargs

    @staticmethod
    def _normalize_error(err: ErrorInput, size: int, name: str) -> ErrorInput:
        """Normalize scalar/array error input and validate shape."""
        if err is None:
            return None
        if isinstance(err, np.ndarray):
            arr = as_1d(err)
            if arr.shape != (size,):
                raise ValueError(f"ErrorBar_DP2: {name} must be scalar or have shape {(size,)}, got {arr.shape}")
            return arr

        return float(err)

    @staticmethod
    def _plotly_error_axis_kwargs(params: ErrorBarParams, err: ErrorInput) -> dict[str, Any]:
        """Create Plotly error-axis configuration."""
        if isinstance(err, np.ndarray):
            kwargs: dict[str, Any] = {
                "type": "data",
                "array": err.tolist(),
                "visible": True,
            }
        else:
            assert err is not None
            kwargs = {
                "type": "constant",
                "value": float(err),
                "visible": True,
            }

        if params.color is not None:
            kwargs["color"] = params.color.to_plotly()
        if params.capsize is not None:
            kwargs["width"] = params.capsize

        thickness = params.elinewidth if params.elinewidth is not None else params.capthick
        if thickness is not None:
            kwargs["thickness"] = thickness
        return kwargs
