"""One polyline."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.lining import Line, LineParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
Line(x, np.sin(x), LineParameter(color=Color.from_name("navy"), linewidth=2.5)).render_matplotlib(
    canvas
)
Line(x, np.cos(x), LineParameter(linestyle="--")).render_matplotlib(canvas)
canvas.save("line.png")
