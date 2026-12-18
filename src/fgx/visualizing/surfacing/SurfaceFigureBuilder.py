"""Builder for a single 3D scene on either backend."""

from __future__ import annotations

from fgx.visualizing._shared import require_plotly
from fgx.visualizing.elementing.canvasing import Canvas, MatplotlibCanvas, PlotlyCanvas

_PIXELS_PER_INCH = 100.0
"""Plotly pixels per figure-size inch (matplotlib's default dpi)."""


class SurfaceFigureBuilder:
    """Create a single 3D scene and return it wrapped in a :class:`Canvas`.

    Unlike :class:`~fgx.visualizing.composing.FigureBuilder`, this builder makes
    one 3D axes/scene (not a grid) so surfacing elements can render into it. The
    returned canvases are the existing wrappers, whose ``save`` / ``show`` work
    unchanged on a 3D figure.
    """

    def build(self, backend: str, figsize: tuple[float, float] | None = None) -> Canvas:
        """Return a canvas over a fresh 3D scene for ``backend``.

        Args:
            backend: ``"matplotlib"`` or ``"plotly"``.
            figsize: Optional figure size ``(width, height)`` in inches; plotly
                uses 100 pixels per inch (matplotlib's default dpi).

        Returns:
            A :class:`MatplotlibCanvas` over 3D axes, or a :class:`PlotlyCanvas`.

        Raises:
            ValueError: If ``backend`` is not ``"matplotlib"`` or ``"plotly"``.
            ImportError: If ``backend`` is ``"plotly"`` and plotly is not installed.
        """
        if backend == "matplotlib":
            import matplotlib.pyplot as plt

            figure = plt.figure(figsize=figsize)
            axes = figure.add_subplot(projection="3d")
            return MatplotlibCanvas(axes)
        if backend == "plotly":
            go = require_plotly()
            plotly_figure = go.Figure()
            if figsize is not None:
                plotly_figure.update_layout(
                    width=round(figsize[0] * _PIXELS_PER_INCH),
                    height=round(figsize[1] * _PIXELS_PER_INCH),
                )
            return PlotlyCanvas(plotly_figure)
        raise ValueError(f"Unsupported backend: {backend!r}")

    def set_labels(self, canvas: Canvas, backend: str, x: str, y: str, z: str) -> None:
        """Set the three axis labels of the scene wrapped by ``canvas``.

        Raises:
            ValueError: If ``backend`` is not ``"matplotlib"`` or ``"plotly"``.
        """
        if backend == "matplotlib":
            assert isinstance(canvas, MatplotlibCanvas)
            axes = canvas.ax()
            axes.set_xlabel(x)
            axes.set_ylabel(y)
            axes.set_zlabel(z)  # type: ignore[attr-defined]
        elif backend == "plotly":
            assert isinstance(canvas, PlotlyCanvas)
            canvas.fig().update_layout(scene={"xaxis_title": x, "yaxis_title": y, "zaxis_title": z})
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")

    def set_title(self, canvas: Canvas, backend: str, title: str) -> None:
        """Set the scene title of ``canvas``.

        Raises:
            ValueError: If ``backend`` is not ``"matplotlib"`` or ``"plotly"``.
        """
        if backend == "matplotlib":
            assert isinstance(canvas, MatplotlibCanvas)
            canvas.ax().set_title(title)
        elif backend == "plotly":
            assert isinstance(canvas, PlotlyCanvas)
            canvas.fig().update_layout(title=title)
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")
