"""Composite plotter that renders multiple child plotters on one axis."""

from __future__ import annotations

import logging
from collections.abc import Iterable

from fgx.visualizing.dataplotting.DataPlotter import DataPlotter, MatplotlibAxes, PlotlyAxes

logger = logging.getLogger(__name__)


class DP_Collection(DataPlotter):
    """Composite plotter that forwards render calls to child plotters.

    Args:
        plotters: Optional iterable used to initialize the collection.
        single_label: If ``True``, only the first child plotter keeps its label.
    """

    def __init__(self, plotters: Iterable[DataPlotter] | None = None, single_label: bool = True):
        """Build a new collection plotter."""
        self.plotters: list[DataPlotter] = list(plotters) if plotters is not None else []
        self.single_label = single_label

    def add(self, plotter: DataPlotter) -> None:
        """Append one child plotter.

        Args:
            plotter: Plotter to append.
        """
        self.plotters.append(plotter)

    def extend(self, plotters: Iterable[DataPlotter]) -> None:
        """Append multiple child plotters.

        Args:
            plotters: Plotters to append.
        """
        self.plotters.extend(plotters)

    def _matplotlib_plot(self, axis: MatplotlibAxes) -> None:
        """Render all child plotters on the same Matplotlib axis.

        Args:
            axis: Target Matplotlib axis wrapper.
        """
        logger.debug("Plotting DP_Collection with %d plotters to Matplotlib.", len(self.plotters))
        self._plot_all(axis, backend="matplotlib")

    def _plotly_plot(self, axis: PlotlyAxes) -> None:
        """Render all child plotters on the same Plotly axis.

        Args:
            axis: Target Plotly axis wrapper.
        """
        logger.debug("Plotting DP_Collection with %d plotters to Plotly.", len(self.plotters))
        self._plot_all(axis, backend="plotly")

    def _plot_all(self, axis: MatplotlibAxes | PlotlyAxes, backend: str) -> None:
        """Render child plotters while optionally suppressing duplicated labels."""
        for idx, plotter in enumerate(self.plotters):
            should_suppress = self.single_label and idx > 0
            was_active = bool(getattr(plotter, "_label_active", True))

            if should_suppress and was_active:
                plotter._deactivate_label()
            try:
                if backend == "matplotlib":
                    plotter._matplotlib_plot(axis)  # type: ignore[arg-type]
                else:
                    plotter._plotly_plot(axis)  # type: ignore[arg-type]
            finally:
                if should_suppress and was_active:
                    plotter._activate_label()

    def _deactivate_label(self) -> None:
        """Deactivate labels for every child plotter in the collection."""
        super()._deactivate_label()
        for plotter in self.plotters:
            plotter._deactivate_label()

    def _activate_label(self) -> None:
        """Activate labels for every child plotter in the collection."""
        super()._activate_label()
        for plotter in self.plotters:
            plotter._activate_label()
