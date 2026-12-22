"""A filled curve on a wall of the scene: the density of the feature behind the ridges."""

import numpy as np

from fgx.visualizing._surfacing import SurfaceFigureBuilder, WallArea

builder = SurfaceFigureBuilder()
panel = builder.build("matplotlib", figsize=(4.6, 3.6))
x = np.linspace(-3.0, 3.0, 60)
WallArea(x, np.exp(-(x**2)), y_position=1.0).render_matplotlib(panel)
panel.save("wall_area.png")
