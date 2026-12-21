"""A cloud of points as a plot."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.plotting import ScatterPlot

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
rng = RandomGenerator(0)
x = rng.uniform(0.0, 6.0, 100)
ScatterPlot(x, np.sin(x) + rng.normal(0.0, 0.2, 100)).render_matplotlib(canvas)
canvas.save("scatter_plot.png")
