"""A cloud of points in space."""

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.surfacing import Scatter3D, SurfaceFigureBuilder

builder = SurfaceFigureBuilder()
canvas = builder.build("matplotlib", figsize=(4.6, 3.6))
rng = RandomGenerator(0)
x, y = rng.normal(0.0, 1.0, 120), rng.normal(0.0, 1.0, 120)
Scatter3D(x, y, x * y).render_matplotlib(canvas)
canvas.save("scatter_3d.png")
