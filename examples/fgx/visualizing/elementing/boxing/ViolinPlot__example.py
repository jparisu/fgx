"""The whole shape of a sample, mirrored."""

import matplotlib.pyplot as plt

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.boxing import ViolinPlot, ViolinPlotParameter
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
rng = RandomGenerator(0)
ViolinPlot(rng.normal(0.0, 1.0, 200), position=1.0).render_matplotlib(canvas)
ViolinPlot(
    rng.normal(1.0, 2.0, 200), position=2.0, params=ViolinPlotParameter(show_box=True)
).render_matplotlib(canvas)
canvas.save("violin_plot.png")
