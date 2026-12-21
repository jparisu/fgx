"""A filled curve standing at one x position: one slice of a ridgeline."""

import numpy as np

from fgx.visualizing.surfacing import RidgeArea, SurfaceFigureBuilder

builder = SurfaceFigureBuilder()
canvas = builder.build("matplotlib", figsize=(4.6, 3.6))
y = np.linspace(-3.0, 3.0, 60)
for position in (0.0, 1.0, 2.0):
    RidgeArea(position, y, np.exp(-((y - position) ** 2))).render_matplotlib(canvas)
canvas.save("ridge_area.png")
