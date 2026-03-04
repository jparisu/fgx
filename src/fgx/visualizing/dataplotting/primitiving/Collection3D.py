"""Composite plotter that renders multiple 3D child plotters on one axis."""

from __future__ import annotations

from collections.abc import Iterable

from fgx.visualizing.dataplotting.DataPlotter3D import DataPlotter3D, MatplotlibAxes3D, PlotlyAxes3D


class DP3_Collection(DataPlotter3D):
    """Composite 3D plotter forwarding render calls to child plotters."""

    def __init__(self, plotters: Iterable[DataPlotter3D] | None = None, single_label: bool = True):
        self.plotters: list[DataPlotter3D] = list(plotters) if plotters is not None else []
        self.single_label = single_label

    def add(self, plotter: DataPlotter3D) -> None:
        self.plotters.append(plotter)

    def extend(self, plotters: Iterable[DataPlotter3D]) -> None:
        self.plotters.extend(plotters)

    def _matplotlib_plot(self, axis: MatplotlibAxes3D) -> None:
        self._plot_all(axis, backend="matplotlib")

    def _plotly_plot(self, axis: PlotlyAxes3D) -> None:
        self._plot_all(axis, backend="plotly")

    def _plot_all(self, axis: MatplotlibAxes3D | PlotlyAxes3D, backend: str) -> None:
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
        super()._deactivate_label()
        for plotter in self.plotters:
            plotter._deactivate_label()

    def _activate_label(self) -> None:
        super()._activate_label()
        for plotter in self.plotters:
            plotter._activate_label()
