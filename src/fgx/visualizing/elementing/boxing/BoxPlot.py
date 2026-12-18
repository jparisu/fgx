"""Box-and-whisker element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.boxing.BoxPlotParameter import BoxPlotParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas


class BoxPlot(DataPlotter):
    """Render a box-and-whisker summary of a 1-D data array."""

    _param_class = BoxPlotParameter

    def __init__(
        self,
        data: Sequence[float],
        label: str | None = None,
        params: BoxPlotParameter | None = None,
        position: float = 1.0,
        width: float | None = None,
    ) -> None:
        """Store the data array, optional label, and styling.

        The ``label`` is stored on the element, not the parameter, so it is
        always applied regardless of param overrides.

        Args:
            data: The 1-D values to summarize.
            label: Optional axis/legend label for the box.
            params: Optional default styling.
            position: The x position of the box (defaults to ``1.0``); set it to
                place several boxes side by side.
            width: Optional box width; the backend default is used when omitted.
        """
        super().__init__(params)
        self.data = data
        self.label = label
        self.position = position
        self.width = width

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the box with ``Axes.boxplot`` at :attr:`position`.

        The box is filled only when a ``color`` is set; ``label`` becomes the
        x tick label at the box position.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling (a :class:`BoxPlotParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        effective = self._effective_params(params)
        color = alpha = show_outliers = None
        if isinstance(effective, BoxPlotParameter):
            color, alpha, show_outliers = (
                effective.color,
                effective.alpha,
                effective.show_outliers,
            )
        ax = canvas.ax()
        kwargs: dict[str, Any] = {
            "positions": [self.position],
            "patch_artist": color is not None,
        }
        if self.width is not None:
            kwargs["widths"] = [self.width]
        if show_outliers is not None:
            kwargs["showfliers"] = show_outliers
        artists = ax.boxplot([list(self.data)], **kwargs)
        if color is not None:
            for patch in artists["boxes"]:
                patch.set_facecolor(color.to_rgba())
                if alpha is not None:
                    patch.set_alpha(alpha)
        if self.label is not None:
            ax.set_xticks([self.position])
            ax.set_xticklabels([self.label])

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the data as one ``go.Box`` trace.

        ``label`` names the trace and ``show_outliers=False`` hides the outlier
        points. :attr:`position` and :attr:`width` are not applied: plotly
        places the box by its trace name.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling (a :class:`BoxPlotParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        trace_kwargs: dict[str, Any] = {"y": list(self.data)}
        if self.label is not None:
            trace_kwargs["name"] = self.label
        if isinstance(effective, BoxPlotParameter):
            if effective.color is not None:
                trace_kwargs["fillcolor"] = effective._color_to_plotly(effective.color)
            if effective.alpha is not None:
                trace_kwargs["opacity"] = effective.alpha
            if effective.show_outliers is not None:
                trace_kwargs["boxpoints"] = "outliers" if effective.show_outliers else False
        canvas.fig().add_trace(go.Box(**trace_kwargs))
