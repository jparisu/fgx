"""Plotly canvas wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fgx.visualizing.elementing.canvasing.Canvas import Canvas

if TYPE_CHECKING:
    from plotly.graph_objects import Figure
else:
    Figure = Any


class PlotlyCanvas(Canvas):
    """Wrap a :class:`plotly.graph_objects.Figure`."""

    def __init__(self, fig: Figure) -> None:
        """Initialize the canvas.

        Args:
            fig: The plotly figure to draw onto.
        """
        self._fig = fig

    def fig(self) -> Figure:
        """Return the wrapped plotly figure."""
        return self._fig

    def save(self, path: str) -> None:
        """Persist the figure via ``fig.write_image`` (requires ``kaleido``)."""
        self._fig.write_image(path)

    def show(self) -> None:
        """Display the figure via ``fig.show``."""
        self._fig.show()
