"""A curve with the area under it shaded: a density."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.plotting import FilledLinePlot

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
FilledLinePlot(x, np.exp(-((x - 3.0) ** 2))).render_matplotlib(canvas)
canvas.save("filled_line_plot.png")
