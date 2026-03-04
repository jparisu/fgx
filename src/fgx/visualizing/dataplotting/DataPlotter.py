"""Base abstractions for plotting primitives across Matplotlib and Plotly."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots


@dataclass
class PlotlyAxes:
    """Thin Plotly axis wrapper used by plotters.

    Args:
        fig: Plotly figure that receives traces.
        row: Optional subplot row index.
        col: Optional subplot column index.
    """

    fig: go.Figure
    row: int | None = None
    col: int | None = None

    def add_trace(self, trace: Any) -> None:
        """Add a trace to the configured figure/subplot.

        Args:
            trace: Plotly trace object.
        """
        self.fig.add_trace(trace, row=self.row, col=self.col)

    def show(self) -> None:
        """Display the wrapped Plotly figure."""
        self.fig.show()

    def save(self, path: str | Path, **kwargs: Any) -> None:
        """Save the wrapped Plotly figure.

        Uses ``write_html`` for ``.html`` paths and ``write_image`` otherwise.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() in {".html", ".htm"}:
            self.fig.write_html(str(target), **kwargs)
            return
        self.fig.write_image(str(target), **kwargs)


@dataclass
class MatplotlibAxes:
    """Thin Matplotlib axis wrapper used by plotters.

    Args:
        ax: Target axis for drawing.
        fig: Parent figure of ``ax``.
    """

    ax: plt.Axes
    fig: plt.Figure

    def show(self) -> None:
        """Display the wrapped Matplotlib figure."""
        self.fig.show()

    def save(self, path: str | Path, **kwargs: Any) -> None:
        """Save the wrapped Matplotlib figure."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(str(target), **kwargs)


class DataPlotter(ABC):
    """Abstract plotter interface supporting Matplotlib and Plotly backends."""

    _label_active: bool = True

    def matplotlib_plot(self, axis: MatplotlibAxes | None = None) -> MatplotlibAxes:
        """Render this plotter to Matplotlib.

        Args:
            axis: Existing Matplotlib wrapper. If ``None``, a new figure/axis is created.

        Returns:
            The axis wrapper used for rendering.
        """
        if axis is None:
            fig, ax = plt.subplots()
            axis = MatplotlibAxes(ax=ax, fig=fig)

        self._matplotlib_plot(axis)
        return axis

    def plotly_plot(self, axis: PlotlyAxes | None = None) -> PlotlyAxes:
        """Render this plotter to Plotly.

        Args:
            axis: Existing Plotly wrapper. If ``None``, a new figure is created.

        Returns:
            The axis wrapper used for rendering.
        """
        if axis is None:
            axis = PlotlyAxes(fig=make_subplots())
        self._plotly_plot(axis)
        return axis

    @abstractmethod
    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Backend-specific Matplotlib renderer.

        Args:
            axis: Target Matplotlib axis wrapper.
        """

    @abstractmethod
    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Backend-specific Plotly renderer.

        Args:
            axis: Target Plotly axis wrapper.
        """

    def _deactivate_label(self) -> None:
        """Disable label/legend metadata for this plotter."""
        self._label_active = False

    def _activate_label(self) -> None:
        """Re-enable label/legend metadata for this plotter."""
        self._label_active = True
