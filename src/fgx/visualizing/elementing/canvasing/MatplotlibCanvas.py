"""Matplotlib canvas wrapper."""

from __future__ import annotations

import io
import os
from typing import IO, TYPE_CHECKING, Any

from matplotlib import rc_context, rcParams

from fgx.visualizing.elementing.canvasing.Canvas import Canvas

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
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


class MatplotlibCanvas(Canvas):
    """Wrap a :class:`matplotlib.axes.Axes` and its parent figure.

    PNG, SVG and PDF exports are reproducible: the same figure gives the same
    bytes on every run, because SVG and PDF files carry no creation date and
    SVG element ids do not change between runs.
    """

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
        name = self._suffix_format(path) or self._normalize_format(rcParams["savefig.format"])
        self._savefig(path, name)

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
