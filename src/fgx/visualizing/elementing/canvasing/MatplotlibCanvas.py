"""Matplotlib canvas wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fgx.visualizing.elementing.canvasing.Canvas import Canvas

if TYPE_CHECKING:
    from matplotlib.axes import Axes
else:
    Axes = Any


class MatplotlibCanvas(Canvas):
    """Wrap a :class:`matplotlib.axes.Axes` and its parent figure."""

    def __init__(self, ax: Axes) -> None:
        """Initialize the canvas.

        Args:
            ax: The matplotlib axes to draw onto.
        """
        self._ax = ax

    def ax(self) -> Axes:
        """Return the wrapped matplotlib axes."""
        return self._ax

    def save(self, path: str) -> None:
        """Persist the parent figure via ``ax.figure.savefig``."""
        self._ax.get_figure().savefig(path)  # type: ignore[union-attr]

    def show(self) -> None:
        """Display the parent figure via ``ax.figure.show``."""
        self._ax.get_figure().show()  # type: ignore[union-attr]
