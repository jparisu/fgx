"""Abstract backend panel wrapper."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fgx.visualizing.coloring import Color
    from fgx.visualizing.elementing.basing.DataPlotter import DataPlotter
    from fgx.visualizing.elementing.basing.DataPlotterParameter import DataPlotterParameter


class Panel(ABC):
    """The drawing area of one plot: a backend axis/figure pair.

    A ``Panel`` is where elements are drawn. It draws a
    :class:`~fgx.visualizing.elementing.DataPlotter` with the method of its
    backend, sets the ticks, limits and legend of its axes, and exports
    (to a file or to in-memory bytes) or displays its figure. Callers own the
    creation of the figure and the axes. Every backend difference of these
    operations lives in the two subclasses, so code that draws on a panel never
    checks which backend it has.
    """

    @abstractmethod
    def backend_figure(self) -> Any:
        """Return the backend's own figure object.

        Returns:
            The ``matplotlib.figure.Figure`` or the
            ``plotly.graph_objects.Figure`` the panel draws on.
        """

    @abstractmethod
    def draw(
        self,
        plotter: DataPlotter,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw an element on the panel with the method of the panel's backend.

        Args:
            plotter: The element to draw.
            params: Optional call-site styling, passed to the element's render
                method.
        """

    @abstractmethod
    def set_x_ticks(self, ticks: Mapping[float, str]) -> None:
        """Set explicit x ticks: a text at each position.

        Args:
            ticks: Tick texts by tick position.
        """

    @abstractmethod
    def set_x_limits(self, low: float, high: float) -> None:
        """Set the x range.

        Args:
            low: Left end of the range.
            high: Right end of the range.
        """

    @abstractmethod
    def hide_ticks(self) -> None:
        """Remove the tick marks and the tick numbers of both axes."""

    @abstractmethod
    def hide_y_ticks(self) -> None:
        """Remove the y tick numbers, for a y axis that carries no meaningful scale."""

    @abstractmethod
    def add_headroom(self, factor: float, data_max: float) -> None:
        """Pin the y range at ``0`` and leave room above the tallest drawing.

        The tallest drawing then fills ``1 - factor`` of the height. Nothing
        changes when ``factor`` is not in ``(0, 1)``.

        Args:
            factor: Share of the height left empty above the tallest drawing.
            data_max: The largest y value drawn, for backends that cannot read
                it back from the axes.
        """

    @abstractmethod
    def add_color_legend(self, labels: Sequence[str], colors: Sequence[Color]) -> None:
        """Add a legend with one colored patch per label, in the top-right corner.

        Args:
            labels: The legend texts.
            colors: One color per label.
        """

    @abstractmethod
    def close(self) -> bool:
        """Close the panel's figure, freeing its memory, when the backend needs it.

        Returns:
            ``True`` when a figure was closed, ``False`` when the backend needs
            no closing.
        """

    @abstractmethod
    def save(self, path: str | os.PathLike[str], **kwargs: Any) -> None:
        """Persist the wrapped figure to a file, choosing the format from its suffix.

        Args:
            path: Destination file path; its suffix (e.g. ``.png``, ``.svg``,
                ``.html``) selects the output format.
            **kwargs: Backend-specific export options, as in :meth:`to_bytes`.
        """

    @abstractmethod
    def to_bytes(self, format: str = "png", **kwargs: Any) -> bytes:
        """Export the wrapped figure in memory.

        Args:
            format: Output format name (e.g. ``"png"``, ``"svg"``, ``"pdf"``),
                case-insensitive, with or without a leading dot.
            **kwargs: Backend-specific export options.

        Returns:
            The encoded figure.
        """

    @abstractmethod
    def show(self) -> None:
        """Display the wrapped figure."""

    @staticmethod
    def _normalize_format(format: str) -> str:
        """Return ``format`` lower-cased and without a leading dot."""
        return format.strip().lower().lstrip(".")

    @staticmethod
    def _suffix_format(path: str | os.PathLike[str]) -> str:
        """Return the lower-cased file suffix of ``path`` without its dot.

        Returns ``""`` when ``path`` has no suffix or is not a path (a file
        object, for example).
        """
        if not isinstance(path, str | os.PathLike):
            return ""
        return Path(path).suffix.lower().lstrip(".")
