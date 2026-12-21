"""How often values fall in each bin; numpy bins them, so both backends draw the same bars."""

import matplotlib.pyplot as plt

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.histograming import Histogram, HistogramParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
data = RandomGenerator(0).normal(0.0, 1.0, 400)
Histogram(data, bins=20, params=HistogramParameter(density=True)).render_matplotlib(canvas)
canvas.save("histogram.png")
