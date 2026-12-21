"""Several curves over the same x, each in its own colour."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.plotting import MultiLinePlot

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
MultiLinePlot([np.sin(x), np.sin(x + 0.7), np.sin(x + 1.4)], x=x).render_matplotlib(canvas)
canvas.save("multi_line_plot.png")
