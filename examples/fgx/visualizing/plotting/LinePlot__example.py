"""A line, or a one-axis HyperPlane drawn as one."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.mathing.dataholding import Grid, HyperPlane
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.plotting import LinePlot

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
grid = Grid({"x": np.linspace(0.0, 6.0, 60)})
LinePlot.from_hyperplane(HyperPlane.from_function(grid, np.sin)).render_matplotlib(canvas)
canvas.save("line_plot.png")
