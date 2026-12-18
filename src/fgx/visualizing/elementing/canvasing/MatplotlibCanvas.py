"""Matplotlib canvas wrapper."""

from __future__ import annotations

import io
import os
from typing import TYPE_CHECKING, Any

from fgx.visualizing.elementing.canvasing.Canvas import Canvas

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
else:
    Axes = Any
    Figure = Any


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

    def figure(self) -> Figure:
        """Return the matplotlib figure that owns the wrapped axes.

        Returns:
            The parent (top-level) :class:`matplotlib.figure.Figure`.
        """
        figure: Any = self._ax.get_figure()
        # Axes inside a SubFigure report the SubFigure; walk up to the root
        # Figure, which is the one that can be saved and shown.
        while getattr(figure, "_parent", None) is not None:
            figure = figure._parent
        root: Figure = figure
        return root

    def save(self, path: str | os.PathLike[str]) -> None:
        """Persist the parent figure via ``Figure.savefig``.

        The format follows the file suffix (``.png``, ``.svg``, ``.pdf``,
        ``.jpg``, ...); a path without a suffix is written as PNG.

        Args:
            path: Destination file path.

        Raises:
            ValueError: If the suffix names a format matplotlib cannot write.
            FileNotFoundError: If the destination directory does not exist.
        """
        self.figure().savefig(path)

    def to_bytes(self, format: str = "png", **kwargs: Any) -> bytes:
        """Encode the parent figure in memory via ``Figure.savefig``.

        Args:
            format: Any format matplotlib can write (e.g. ``"png"``, ``"svg"``,
                ``"pdf"``, ``"jpg"``); case-insensitive.
            **kwargs: Extra ``savefig`` options such as ``dpi``,
                ``bbox_inches`` or ``transparent``.

        Returns:
            The encoded figure.

        Raises:
            ValueError: If matplotlib cannot write ``format``.
        """
        figure = self.figure()
        name = self._normalize_format(format)
        supported = figure.canvas.get_supported_filetypes()
        if name not in supported:
            raise ValueError(
                f"Unsupported matplotlib export format {format!r}; "
                f"supported: {', '.join(sorted(supported))}"
            )
        buffer = io.BytesIO()
        figure.savefig(buffer, format=name, **kwargs)
        return buffer.getvalue()

    def show(self) -> None:
        """Display the parent figure via ``Figure.show``."""
        self.figure().show()
