"""Base abstractions for 3D plotting primitives across Matplotlib and Plotly."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import plotly.graph_objects as go


@dataclass
class PlotlyAxes3D:
    """Thin Plotly 3D axis wrapper used by plotters."""

    fig: go.Figure
    scene: str = "scene"

    def add_trace(self, trace: Any) -> None:
        """Add a 3D trace to the configured Plotly scene."""
        if hasattr(trace, "update"):
            trace.update(scene=self.scene)
        self.fig.add_trace(trace)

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
class MatplotlibAxes3D:
    """Thin Matplotlib 3D axis wrapper used by plotters."""

    ax: Any
    fig: plt.Figure

    def show(self) -> None:
        """Display the wrapped Matplotlib figure."""
        self.fig.show()

    def save(self, path: str | Path, **kwargs: Any) -> None:
        """Save the wrapped Matplotlib figure."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(str(target), **kwargs)


class DataPlotter3D(ABC):
    """Abstract 3D plotter interface for Matplotlib and Plotly backends."""

    _label_active: bool = True

    def matplotlib_plot(self, axis: MatplotlibAxes3D | None = None) -> MatplotlibAxes3D:
        """Render this 3D plotter to Matplotlib."""
        if axis is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")
            axis = MatplotlibAxes3D(ax=ax, fig=fig)

        self._matplotlib_plot(axis)
        return axis

    def plotly_plot(self, axis: PlotlyAxes3D | None = None) -> PlotlyAxes3D:
        """Render this 3D plotter to Plotly."""
        if axis is None:
            axis = PlotlyAxes3D(fig=go.Figure())
        self._plotly_plot(axis)
        return axis

    @abstractmethod
    def _matplotlib_plot(self, axis: MatplotlibAxes3D) -> None:
        """Backend-specific Matplotlib 3D renderer."""

    @abstractmethod
    def _plotly_plot(self, axis: PlotlyAxes3D) -> None:
        """Backend-specific Plotly 3D renderer."""

    def _deactivate_label(self) -> None:
        """Disable label/legend metadata for this plotter."""
        self._label_active = False

    def _activate_label(self) -> None:
        """Re-enable label/legend metadata for this plotter."""
        self._label_active = True
