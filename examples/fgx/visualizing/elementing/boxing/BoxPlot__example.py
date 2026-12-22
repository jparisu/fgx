"""The quartiles and outliers of a sample."""

import matplotlib.pyplot as plt

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.boxing import BoxPlot, BoxPlotParameter
from fgx.visualizing.elementing.paneling import MatplotlibPanel

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
rng = RandomGenerator(0)
BoxPlot(rng.normal(0.0, 1.0, 200), position=1.0).render_matplotlib(panel)
BoxPlot(
    rng.normal(1.0, 2.0, 200), position=2.0, params=BoxPlotParameter(show_outliers=True)
).render_matplotlib(panel)
panel.save("box_plot.png")
