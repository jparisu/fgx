"""Violin (kernel-density) element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.boxing.ViolinPlotParameter import ViolinPlotParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas


class ViolinPlot(DataPlotter):
    """Render a kernel-density estimate as a mirrored violin shape."""

    _param_class = ViolinPlotParameter

    def __init__(
        self,
        data: Sequence[float],
        label: str | None = None,
        params: ViolinPlotParameter | None = None,
        position: float = 1.0,
        width: float | None = None,
    ) -> None:
        """Store the data array, optional label, and styling.

        Args:
            data: The 1-D values to estimate.
            label: Optional axis/legend label for the violin.
            params: Optional default styling.
            position: The x position of the violin (defaults to ``1.0``); set it
                to place several violins side by side.
            width: Optional violin width; the backend default is used when omitted.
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
        """Draw the violin with ``Axes.violinplot`` at :attr:`position`.

        A set ``color`` fills the body and its extrema bars, ``show_box``
        overlays a box without outliers (a fifth of :attr:`width`, else ``0.1``
        wide) and ``label`` becomes the x tick label.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling (a :class:`ViolinPlotParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        effective = self._effective_params(params)
        color = alpha = show_box = None
        if isinstance(effective, ViolinPlotParameter):
            color, alpha, show_box = effective.color, effective.alpha, effective.show_box
        ax = canvas.ax()
        violin_kwargs: dict[str, Any] = {"positions": [self.position]}
        if self.width is not None:
            violin_kwargs["widths"] = self.width
        artists = ax.violinplot([list(self.data)], **violin_kwargs)
        if color is not None:
            for body in cast("list[Any]", artists["bodies"]):
                body.set_facecolor(color.to_rgba())
                if alpha is not None:
                    body.set_alpha(alpha)
            # The extrema/median line-collections (cbars, cmins, cmaxes, ...) default
            # to the next color in the property cycle -- a different color per violin.
            # Tie them to the violin's own color so the min-max bar matches its body.
            for part_name in ("cbars", "cmins", "cmaxes", "cmeans", "cmedians"):
                part = artists.get(part_name)
                if part is not None:
                    part.set_color(color.to_rgba())
        if show_box:
            box_width = self.width * 0.2 if self.width is not None else 0.1
            ax.boxplot(
                [list(self.data)], positions=[self.position], widths=box_width, showfliers=False
            )
        if self.label is not None:
            ax.set_xticks([self.position])
            ax.set_xticklabels([self.label])

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the data as one ``go.Violin`` trace that ends at the data extrema.

        ``spanmode="hard"`` matches matplotlib, ``show_box`` toggles the inner
        box and ``label`` names the trace. :attr:`position` and :attr:`width`
        are not applied: plotly places the violin by its trace name.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling (a :class:`ViolinPlotParameter` or a dict of
                its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        go = require_plotly()
        effective = self._effective_params(params)
        # "hard" ends each violin at the data extrema, as matplotlib does.
        trace_kwargs: dict[str, Any] = {"y": list(self.data), "spanmode": "hard"}
        if self.label is not None:
            trace_kwargs["name"] = self.label
        if isinstance(effective, ViolinPlotParameter):
            if effective.color is not None:
                trace_kwargs["fillcolor"] = effective._color_to_plotly(effective.color)
            if effective.alpha is not None:
                trace_kwargs["opacity"] = effective.alpha
            if effective.show_box is not None:
                trace_kwargs["box_visible"] = effective.show_box
        canvas.fig().add_trace(go.Violin(**trace_kwargs))
