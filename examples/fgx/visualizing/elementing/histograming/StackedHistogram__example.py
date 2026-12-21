"""A histogram split by group, one bar on top of the other."""

import matplotlib.pyplot as plt

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.histograming import StackedHistogram

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
rng = RandomGenerator(0)
groups = [rng.normal(-1.0, 0.8, 200), rng.normal(1.0, 0.8, 300)]
StackedHistogram(groups, bins=20, labels=["no", "yes"]).render_matplotlib(canvas)
canvas.save("stacked_histogram.png")
