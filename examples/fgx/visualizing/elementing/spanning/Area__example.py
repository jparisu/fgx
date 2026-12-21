"""The region between two curves."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.spanning import Area, AreaParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
style = AreaParameter(color=Color.from_name("seagreen"), alpha=0.35)
Area(x, np.sin(x) - 0.3, np.sin(x) + 0.3, style).render_matplotlib(canvas)
canvas.save("area.png")
