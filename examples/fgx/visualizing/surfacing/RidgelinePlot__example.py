"""One density per position, one behind the other: how a distribution moves."""

import numpy as np

from fgx.visualizing.surfacing import RidgelinePlot, SurfaceFigureBuilder

builder = SurfaceFigureBuilder()
canvas = builder.build("matplotlib", figsize=(4.6, 3.6))
positions = np.linspace(0.0, 6.0, 9)
y = np.linspace(-3.0, 3.0, 80)
densities = [np.exp(-((y - np.sin(p)) ** 2) / 0.4) for p in positions]
RidgelinePlot(positions, y, densities).render_matplotlib(canvas)
canvas.save("ridgeline_plot.png")
