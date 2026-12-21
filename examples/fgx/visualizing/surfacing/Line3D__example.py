"""One line in space."""

import numpy as np

from fgx.visualizing.surfacing import Line3D, SurfaceFigureBuilder

builder = SurfaceFigureBuilder()
canvas = builder.build("matplotlib", figsize=(4.6, 3.6))
t = np.linspace(0.0, 6.0, 80)
Line3D(t, np.sin(t), np.cos(t)).render_matplotlib(canvas)
canvas.save("line_3d.png")
