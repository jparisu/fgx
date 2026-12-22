"""Matplotlib panel wrapper."""

from __future__ import annotations

import io
import os
from collections.abc import Mapping, Sequence
from typing import IO, TYPE_CHECKING, Any

import numpy as np
from matplotlib import rc_context, rcParams

from fgx.visualizing.elementing.paneling.Panel import Panel

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from fgx.visualizing.coloring import Color
    from fgx.visualizing.elementing.basing.DataPlotter import DataPlotter
    from fgx.visualizing.elementing.basing.DataPlotterParameter import DataPlotterParameter
else:
    Axes = Any
    Figure = Any

_UNDATED_METADATA: dict[str, dict[str, None]] = {
    "svg": {"Date": None},
    "pdf": {"CreationDate": None},
}
"""``savefig`` metadata that leaves out the creation time, per format."""

_SVG_HASH_SALT = "fgx"
"""Fixed salt for the SVG element ids, which matplotlib otherwise draws at random."""


class MatplotlibPanel(Panel):
    """Wrap a :class:`matplotlib.axes.Axes` and its parent figure.

    PNG, SVG and PDF exports are reproducible: the same figure gives the same
    bytes on every run, because SVG and PDF files carry no creation date and
    SVG element ids do not change between runs.
    """

    def __init__(self, ax: Axes) -> None:
        """Initialize the panel.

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

    def backend_figure(self) -> Figure:
        """Return the matplotlib figure that owns the wrapped axes (see :meth:`figure`).

        Returns:
            The parent (top-level) :class:`matplotlib.figure.Figure`.
        """
        return self.figure()

    def draw(
        self,
        plotter: DataPlotter,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw an element with its ``render_matplotlib`` method.

        Args:
            plotter: The element to draw.
            params: Optional call-site styling of the element.
        """
        plotter.render_matplotlib(self, params)

    def set_x_ticks(self, ticks: Mapping[float, str]) -> None:
        """Set explicit x ticks with ``Axes.set_xticks``.

        Args:
            ticks: Tick texts by tick position.
        """
        self._ax.set_xticks(list(ticks.keys()), list(ticks.values()))

    def set_x_limits(self, low: float, high: float) -> None:
        """Set the x range with ``Axes.set_xlim``.

        Args:
            low: Left end of the range.
            high: Right end of the range.
        """
        self._ax.set_xlim(low, high)

    def hide_ticks(self) -> None:
        """Remove every tick of both axes."""
        self._ax.set_xticks([])
        self._ax.set_yticks([])

    def hide_y_ticks(self) -> None:
        """Remove every y tick."""
        self._ax.set_yticks([])

    def add_headroom(self, factor: float, data_max: float) -> None:
        """Pin the y range at ``0`` above the tallest drawing, read from the axes.

        The tallest drawing is the axes' data limit, so it also covers bars and
        curves drawn by other elements; ``data_max`` is not needed.

        Args:
            factor: Share of the height left empty above the tallest drawing.
            data_max: Ignored on matplotlib.
        """
        if not 0.0 < factor < 1.0:
            return
        ymax = float(self._ax.dataLim.ymax)
        if np.isfinite(ymax) and ymax > 0.0:
            self._ax.set_ylim(0.0, ymax / (1.0 - factor))

    def add_color_legend(self, labels: Sequence[str], colors: Sequence[Color]) -> None:
        """Add a legend of colored patches in the top-right corner.

        Args:
            labels: The legend texts.
            colors: One color per label.
        """
        from matplotlib.patches import Patch

        handles = [
            Patch(facecolor=color.to_rgba(), label=str(label))
            for label, color in zip(labels, colors, strict=True)
        ]
        self._ax.legend(handles=handles, loc="upper right", fontsize="x-small", framealpha=0.6)

    def close(self) -> bool:
        """Close the pyplot figure of the panel.

        Returns:
            ``True``.
        """
        import matplotlib.pyplot as plt

        plt.close(self.figure())
        return True

    def save(self, path: str | os.PathLike[str], **kwargs: Any) -> None:
        """Persist the parent figure via ``Figure.savefig``.

        The format follows the file suffix (``.png``, ``.svg``, ``.pdf``,
        ``.jpg``, ...); a path without a suffix is written as PNG.

        Args:
            path: Destination file path.
            **kwargs: Extra ``savefig`` options such as ``dpi``.

        Raises:
            ValueError: If the suffix names a format matplotlib cannot write.
            FileNotFoundError: If the destination directory does not exist.
        """
        name = self._suffix_format(path) or self._normalize_format(rcParams["savefig.format"])
        self._savefig(path, name, **kwargs)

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
        name = self._normalize_format(format)
        supported = self.figure().canvas.get_supported_filetypes()
        if name not in supported:
            raise ValueError(
                f"Unsupported matplotlib export format {format!r}; "
                f"supported: {', '.join(sorted(supported))}"
            )
        buffer = io.BytesIO()
        self._savefig(buffer, name, format=name, **kwargs)
        return buffer.getvalue()

    def show(self) -> None:
        """Display the parent figure.

        A figure created through pyplot (as fgx creates them) is shown with
        ``matplotlib.pyplot.show``, which keeps the window open until it is
        closed when run from a script. Like ``pyplot.show``, it also shows the
        other open pyplot figures. Any other figure is shown with
        ``Figure.show``.
        """
        import matplotlib.pyplot as plt

        figure = self.figure()
        manager = figure.canvas.manager
        if manager is not None and plt.fignum_exists(manager.num):
            plt.show()
        else:
            figure.show()

    def _savefig(
        self, target: str | os.PathLike[str] | IO[bytes], name: str, **kwargs: Any
    ) -> None:
        """Call ``Figure.savefig`` so that the same figure always gives the same bytes.

        Args:
            target: Destination file path or binary buffer.
            name: Normalized output format, used to pick the metadata to leave out.
            **kwargs: Extra ``savefig`` options; a ``metadata`` dict is merged
                over the undated defaults.
        """
        metadata = {**_UNDATED_METADATA.get(name, {}), **(kwargs.pop("metadata", None) or {})}
        if metadata:
            kwargs["metadata"] = metadata
        with rc_context({"svg.hashsalt": _SVG_HASH_SALT}):
            self.figure().savefig(target, **kwargs)
