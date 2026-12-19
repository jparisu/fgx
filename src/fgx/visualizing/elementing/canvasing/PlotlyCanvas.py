"""Plotly canvas wrapper."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fgx.visualizing._shared import require_kaleido
from fgx.visualizing.elementing.canvasing.Canvas import Canvas

if TYPE_CHECKING:
    from plotly.graph_objects import Figure
else:
    Figure = Any

_TEXT_FORMATS = ("html", "json")
_IMAGE_FORMATS = ("png", "jpg", "jpeg", "webp", "svg", "pdf")


class PlotlyCanvas(Canvas):
    """Wrap a :class:`plotly.graph_objects.Figure`.

    HTML and JSON export only need plotly. Static image export (``png``,
    ``jpg``/``jpeg``, ``webp``, ``svg``, ``pdf``) also needs kaleido, which the
    ``fgx[plotly]`` extra installs. HTML export is reproducible: the page's
    ``div`` id comes from the figure content instead of a random id.
    """

    def __init__(self, fig: Figure) -> None:
        """Initialize the canvas.

        Args:
            fig: The plotly figure to draw onto.
        """
        self._fig = fig

    def fig(self) -> Figure:
        """Return the wrapped plotly figure."""
        return self._fig

    def save(self, path: str | os.PathLike[str]) -> None:
        """Persist the figure, choosing the format from the file suffix.

        ``.html`` and ``.json`` are written by plotly itself; image suffixes
        (``.png``, ``.jpg``, ``.jpeg``, ``.webp``, ``.svg``, ``.pdf``) need kaleido.

        Args:
            path: Destination file path.

        Raises:
            ValueError: If the suffix is missing or names an unsupported format.
            ImportError: If an image format is requested without kaleido.
            FileNotFoundError: If the destination directory does not exist.
        """
        name = self._suffix_format(path)
        if not name:
            raise ValueError(
                f"Cannot infer the plotly export format of {str(path)!r}: add a suffix "
                f"({', '.join('.' + item for item in _TEXT_FORMATS + _IMAGE_FORMATS)})"
            )
        Path(path).write_bytes(self.to_bytes(name))

    def to_bytes(self, format: str = "png", **kwargs: Any) -> bytes:
        """Encode the figure in memory.

        Args:
            format: ``"html"`` (a standalone page), ``"json"`` (the plotly.js
                figure spec), or an image format (``"png"``, ``"jpg"``,
                ``"jpeg"``, ``"webp"``, ``"svg"``, ``"pdf"``); case-insensitive.
            **kwargs: Extra options for ``Figure.to_html`` / ``Figure.to_json`` /
                ``Figure.to_image`` (e.g. ``include_plotlyjs="cdn"``, ``div_id``,
                ``width``, ``height``, ``scale``).

        Returns:
            The encoded figure (UTF-8 text for ``html`` and ``json``).

        Raises:
            ValueError: If ``format`` is not supported.
            ImportError: If an image format is requested without kaleido.
        """
        name = self._normalize_format(format)
        if name == "html":
            kwargs.setdefault("div_id", self._html_div_id())
            html: str = self._fig.to_html(**kwargs)
            return html.encode("utf-8")
        if name == "json":
            text: str = self._fig.to_json(**kwargs)
            return text.encode("utf-8")
        if name in _IMAGE_FORMATS:
            require_kaleido()
            image: bytes = self._fig.to_image(format=name, **kwargs)
            return image
        raise ValueError(
            f"Unsupported plotly export format {format!r}; "
            f"supported: {', '.join(_TEXT_FORMATS + _IMAGE_FORMATS)}"
        )

    def show(self) -> None:
        """Display the figure via ``fig.show``."""
        self._fig.show()

    def _html_div_id(self) -> str:
        """Return an HTML ``div`` id derived from the figure content.

        The same figure always gets the same id, and two different figures
        embedded in one page get different ids.

        Returns:
            ``"fgx-"`` followed by 12 hexadecimal digits.
        """
        digest = hashlib.sha256(self._fig.to_json().encode("utf-8")).hexdigest()
        return f"fgx-{digest[:12]}"
