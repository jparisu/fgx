"""Ordered container of data-plotting elements."""

from __future__ import annotations

from typing import Any

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas


class Collection(DataPlotter):
    """Render an ordered set of :class:`DataPlotter` elements.

    Rendering the collection renders each contained element in insertion order.
    Call-site params are forwarded unchanged to every element as its override;
    each element's own ``_params`` still fill any unset attributes.
    """

    def __init__(self, elements: list[DataPlotter]) -> None:
        """Store the ordered elements.

        Args:
            elements: The elements to render, in order.
        """
        super().__init__(None)
        self.elements = elements

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Render every element on the matplotlib canvas, in insertion order.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling forwarded unchanged to every
                element, where it overrides the element's own params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        for element in self.elements:
            element.render_matplotlib(canvas, params)

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Render every element on the plotly canvas, in insertion order.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling forwarded unchanged to every
                element, where it overrides the element's own params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        for element in self.elements:
            element.render_plotly(canvas, params)
