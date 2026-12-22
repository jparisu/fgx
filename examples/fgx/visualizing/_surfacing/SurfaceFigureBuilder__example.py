"""One 3D scene with its axis labels and title, on either backend."""

import numpy as np

from fgx.visualizing._surfacing import Line3D, SurfaceFigureBuilder

builder = SurfaceFigureBuilder()
panel = builder.build("matplotlib", figsize=(4.6, 3.6))
t = np.linspace(0.0, 12.0, 200)
Line3D(np.cos(t), np.sin(t), t).render_matplotlib(panel)
builder.set_labels(panel, "matplotlib", x="cos t", y="sin t", z="t")
builder.set_title(panel, "matplotlib", "a helix")
panel.save("scene.png")
