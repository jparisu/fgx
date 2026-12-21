"""One curve whose opacity or width follows a weight."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.plotting import WeightedLinePlot

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
weights = np.exp(-((x - 3.0) ** 2))
WeightedLinePlot(x, np.sin(x), weights, mode="opacity").render_matplotlib(canvas)
WeightedLinePlot(x, np.sin(x) - 1.0, 4.0 * weights, mode="width").render_matplotlib(canvas)
canvas.save("weighted_line_plot.png")
