"""Ordered container of data-plotting elements."""

from __future__ import annotations

from typing import Any

from fgx.visualizing.elementing.basing import DataPlotter, DataPlotterParameter
from fgx.visualizing.elementing.paneling import MatplotlibPanel, PlotlyPanel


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
        panel: MatplotlibPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Render every element on the matplotlib panel, in insertion order.

        Args:
            panel: Target matplotlib panel.
            params: Optional call-site styling forwarded unchanged to every
                element, where it overrides the element's own params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        for element in self.elements:
            element.render_matplotlib(panel, params)

    def render_plotly(
        self,
        panel: PlotlyPanel,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Render every element on the plotly panel, in insertion order.

        Args:
            panel: Target plotly panel.
            params: Optional call-site styling forwarded unchanged to every
                element, where it overrides the element's own params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        for element in self.elements:
            element.render_plotly(panel, params)
