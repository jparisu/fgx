"""Abstract data-plotting element base."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from fgx.visualizing.elementing.basing.DataPlotterParameter import DataPlotterParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas


class DataPlotter(ABC):
    """Base for elements that draw fixed data onto a :class:`Canvas`.

    Element data is fixed at construction; the optional styling parameter is
    mutable via its own ``update``. Subclasses set :attr:`_param_class` to their
    concrete :class:`DataPlotterParameter` type and implement the two backend
    render methods.
    """

    _param_class: type[DataPlotterParameter]

    def __init__(self, params: DataPlotterParameter | None = None) -> None:
        """Store the optional styling parameter for this element."""
        self._params = params

    @abstractmethod
    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the element onto a matplotlib canvas."""

    @abstractmethod
    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the element onto a plotly canvas."""

    def _effective_params(
        self,
        params: DataPlotterParameter | dict[str, Any] | None,
    ) -> DataPlotterParameter:
        """Resolve the effective styling parameter for a render call.

        Call-site *params* take priority; any attribute left ``None`` falls back
        to ``self._params``. A dict is converted via ``_param_class.from_dict``.
        When neither source is present, an all-``None`` instance is returned.
        """
        call_site: DataPlotterParameter | None
        if params is None:
            call_site = None
        elif isinstance(params, dict):
            call_site = self._param_class.from_dict(params)
        else:
            call_site = params

        if call_site is not None and self._params is not None:
            return call_site.merge_defaults(self._params)
        if call_site is not None:
            return call_site
        if self._params is not None:
            return self._params
        return self._param_class()
