"""One 3D scene with its axis labels and title, on either backend."""

import numpy as np

from fgx.visualizing.surfacing import Line3D, SurfaceFigureBuilder

builder = SurfaceFigureBuilder()
canvas = builder.build("matplotlib", figsize=(4.6, 3.6))
t = np.linspace(0.0, 12.0, 200)
Line3D(np.cos(t), np.sin(t), t).render_matplotlib(canvas)
builder.set_labels(canvas, "matplotlib", x="cos t", y="sin t", z="t")
builder.set_title(canvas, "matplotlib", "a helix")
canvas.save("scene.png")
