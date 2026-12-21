"""One sample as a histogram, a box or a violin, by name."""

import matplotlib.pyplot as plt

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.plotting import DistributionPlot

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
DistributionPlot(
    RandomGenerator(0).normal(0.0, 1.0, 300), kind="histogram", bins=24
).render_matplotlib(canvas)
canvas.save("distribution_plot.png")
