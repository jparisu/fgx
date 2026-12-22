"""Plotly panel wrapper."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.visualizing._shared import require_kaleido
from fgx.visualizing.elementing.paneling.Panel import Panel

if TYPE_CHECKING:
    from plotly.graph_objects import Figure

    from fgx.visualizing.coloring import Color
    from fgx.visualizing.elementing.basing.DataPlotter import DataPlotter
    from fgx.visualizing.elementing.basing.DataPlotterParameter import DataPlotterParameter
else:
    Figure = Any

_TEXT_FORMATS = ("html", "json")
_IMAGE_FORMATS = ("png", "jpg", "jpeg", "webp", "svg", "pdf")


class PlotlyPanel(Panel):
    """Wrap a :class:`plotly.graph_objects.Figure`.

    HTML and JSON export only need plotly. Static image export (``png``,
    ``jpg``/``jpeg``, ``webp``, ``svg``, ``pdf``) also needs kaleido, which the
    ``fgx[plotly]`` extra installs. HTML export is reproducible: the page's
    ``div`` id comes from the figure content instead of a random id.
    """

    def __init__(self, fig: Figure) -> None:
        """Initialize the panel.

        Args:
            fig: The plotly figure to draw onto.
        """
        self._fig = fig

    def fig(self) -> Figure:
        """Return the wrapped plotly figure."""
        return self._fig

    def backend_figure(self) -> Figure:
        """Return the wrapped plotly figure (see :meth:`fig`).

        Returns:
            The :class:`plotly.graph_objects.Figure`.
        """
        return self._fig

    def draw(
        self,
        plotter: DataPlotter,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw an element with its ``render_plotly`` method.

        Args:
            plotter: The element to draw.
            params: Optional call-site styling of the element.

        Raises:
            ImportError: If plotly is not installed.
        """
        plotter.render_plotly(self, params)

    def set_x_ticks(self, ticks: Mapping[float, str]) -> None:
        """Set explicit x ticks as an array tick mode.

        Args:
            ticks: Tick texts by tick position.
        """
        self._fig.update_xaxes(
            tickmode="array", tickvals=list(ticks.keys()), ticktext=list(ticks.values())
        )

    def set_x_limits(self, low: float, high: float) -> None:
        """Set a fixed x range.

        Args:
            low: Left end of the range.
            high: Right end of the range.
        """
        self._fig.update_xaxes(range=[low, high], autorange=False)

    def hide_ticks(self) -> None:
        """Hide the tick marks and tick labels of both axes."""
        self._fig.update_xaxes(showticklabels=False, ticks="")
        self._fig.update_yaxes(showticklabels=False, ticks="")

    def hide_y_ticks(self) -> None:
        """Hide the y tick labels."""
        self._fig.update_yaxes(showticklabels=False)

    def add_headroom(self, factor: float, data_max: float) -> None:
        """Set the y range from ``0`` to ``data_max / (1 - factor)``.

        Args:
            factor: Share of the height left empty above the tallest drawing.
            data_max: The largest y value drawn (plotly cannot read it back
                before the figure is shown).
        """
        if not 0.0 < factor < 1.0:
            return
        if np.isfinite(data_max) and data_max > 0.0:
            self._fig.update_yaxes(range=[0.0, data_max / (1.0 - factor)])

    def add_color_legend(self, labels: Sequence[str], colors: Sequence[Color]) -> None:
        """Do nothing: plotly lists the labelled traces in the figure legend itself.

        Args:
            labels: The legend texts.
            colors: One color per label.
        """

    def close(self) -> bool:
        """Do nothing: plotly figures need no closing.

        Returns:
            ``False``.
        """
        return False

    def save(self, path: str | os.PathLike[str], **kwargs: Any) -> None:
        """Persist the figure, choosing the format from the file suffix.

        ``.html`` and ``.json`` are written by plotly itself; image suffixes
        (``.png``, ``.jpg``, ``.jpeg``, ``.webp``, ``.svg``, ``.pdf``) need kaleido.

        Args:
            path: Destination file path.
            **kwargs: Extra export options, as in :meth:`to_bytes` (e.g.
                ``scale`` for an image).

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
        Path(path).write_bytes(self.to_bytes(name, **kwargs))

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
