"""Distribution plotter from raw samples or a Distribution object."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from fgx.visualizing.elementing import (
    AreaParameter,
    AreaUnderCurve,
    BoxPlot,
    BoxPlotParameter,
    DataPlotter,
    DataPlotterParameter,
    Histogram,
    HistogramParameter,
    ViolinPlot,
    ViolinPlotParameter,
)
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas

if TYPE_CHECKING:
    from fgx.mathing.distributing import Distribution
    from fgx.mathing.randoming import RandomGenerator

_SAMPLE_KIND_PARAMS: dict[str, type[DataPlotterParameter]] = {
    "histogram": HistogramParameter,
    "box": BoxPlotParameter,
    "violin": ViolinPlotParameter,
}


class DistributionPlot(DataPlotter):
    """Render a distribution as a histogram, box, violin, or density area.

    The primary constructor consumes raw samples (``kind`` in ``histogram`` /
    ``box`` / ``violin``). Use :meth:`from_distribution` to render a
    :class:`~fgx.mathing.distributing.Distribution` (``density`` by default).
    """

    def __init__(
        self,
        data: Sequence[float],
        kind: str = "histogram",
        bins: int | Sequence[float] | str = "auto",
        label: str | None = None,
        params: DataPlotterParameter | None = None,
    ) -> None:
        """Build a distribution plot from raw samples.

        Args:
            data: The 1-D samples.
            kind: One of ``"histogram"``, ``"box"``, ``"violin"``.
            bins: Bin specification for the histogram kind.
            label: Optional label for box/violin kinds.
            params: Optional styling for the chosen element.

        Raises:
            ValueError: If ``kind`` is not a supported sample kind.
        """
        super().__init__(params)
        if kind not in _SAMPLE_KIND_PARAMS:
            raise ValueError(f"Unsupported sample kind: {kind!r}")
        self._param_class = _SAMPLE_KIND_PARAMS[kind]
        if kind == "histogram":
            self._element: DataPlotter = Histogram(data, bins)
        elif kind == "box":
            self._element = BoxPlot(data, label)
        else:
            self._element = ViolinPlot(data, label)

    @classmethod
    def from_distribution(
        cls,
        distribution: Distribution,
        kind: str = "density",
        x: Sequence[float] | None = None,
        n_points: int = 200,
        rng: RandomGenerator | int | None = None,
        n_samples: int = 1000,
        bins: int | Sequence[float] | str = "auto",
        label: str | None = None,
        params: DataPlotterParameter | None = None,
    ) -> DistributionPlot:
        """Build a distribution plot from a :class:`Distribution`.

        Args:
            distribution: The distribution to render.
            kind: ``"density"`` (default; evaluated from the pdf) or one of the
                sample kinds (``"histogram"`` / ``"box"`` / ``"violin"``), which
                draw ``n_samples`` samples from ``rng``.
            x: Explicit x grid for the density curve; inferred from the 1st/99th
                percentiles when omitted.
            n_points: Number of density-curve points when ``x`` is inferred.
            rng: Random source of the sampled kinds: a
                :class:`~fgx.mathing.randoming.RandomGenerator`, an integer seed,
                or ``None`` for the library default generator (see
                :func:`fgx.mathing.randoming.set_seed`). Ignored by ``density``.
            n_samples: Number of samples to draw for the sampled kinds.
            bins: Bin specification for a sampled histogram.
            label: Optional label for sampled box/violin kinds.
            params: Optional styling.

        Raises:
            ValueError: If ``kind`` is not ``density`` or a supported sample kind.
            TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
        """
        if kind == "density":
            grid, density = _density_curve(distribution, x, n_points)
            return cls._wrap(AreaUnderCurve(grid, density), AreaParameter, params)
        if kind not in _SAMPLE_KIND_PARAMS:
            raise ValueError(f"Unsupported sample kind: {kind!r}")
        samples = np.asarray(distribution.sample(n_samples, rng), dtype=float).reshape(-1)
        return cls(list(samples), kind=kind, bins=bins, label=label, params=params)

    @classmethod
    def _wrap(
        cls,
        element: DataPlotter,
        param_class: type[DataPlotterParameter],
        params: DataPlotterParameter | None,
    ) -> DistributionPlot:
        plot = object.__new__(cls)
        DataPlotter.__init__(plot, params)
        plot._element = element
        plot._param_class = param_class
        return plot

    def render_matplotlib(
        self,
        canvas: MatplotlibCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Draw the wrapped histogram, box, violin or density element.

        Args:
            canvas: Target matplotlib canvas.
            params: Optional call-site styling of that element (its parameter
                class or a dict of its attributes) overriding the stored params.

        Raises:
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        self._element.render_matplotlib(canvas, self._effective_params(params))

    def render_plotly(
        self,
        canvas: PlotlyCanvas,
        params: DataPlotterParameter | dict[str, Any] | None = None,
    ) -> None:
        """Add the wrapped histogram, box, violin or density element.

        Args:
            canvas: Target plotly canvas.
            params: Optional call-site styling of that element (its parameter
                class or a dict of its attributes) overriding the stored params.

        Raises:
            ImportError: If plotly is not installed.
            KeyError: If a ``params`` dict names an unknown styling attribute.
            TypeError: If a ``params`` dict holds a value of the wrong type.
        """
        self._element.render_plotly(canvas, self._effective_params(params))


def _density_curve(
    distribution: Distribution,
    x: Sequence[float] | None,
    n_points: int,
) -> tuple[list[float], list[float]]:
    if x is None:
        bounds = np.asarray(distribution.percentiles([0.01, 0.99]), dtype=float).reshape(-1)
        grid = np.linspace(float(bounds[0]), float(bounds[-1]), n_points)
    else:
        grid = np.asarray(x, dtype=float)
    density = np.asarray(distribution.pdfs(grid), dtype=float)
    return list(grid), list(density)
