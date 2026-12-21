"""One tick per sample along a baseline: where the data is."""

import matplotlib.pyplot as plt

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.plotting import RugPlot

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
RugPlot(RandomGenerator(0).normal(0.0, 1.0, 80)).render_matplotlib(canvas)
canvas.save("rug_plot.png")
