"""How often values fall in each bin; numpy bins them, so both backends draw the same bars."""

import matplotlib.pyplot as plt

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.histograming import Histogram, HistogramParameter
from fgx.visualizing.elementing.paneling import MatplotlibPanel

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
data = RandomGenerator(0).normal(0.0, 1.0, 400)
Histogram(data, bins=20, params=HistogramParameter(density=True)).render_matplotlib(panel)
panel.save("histogram.png")
