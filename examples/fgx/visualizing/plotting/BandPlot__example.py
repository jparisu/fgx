"""A curve inside its band: a mean with its spread."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.lining import LineParameter
from fgx.visualizing.elementing.spanning import AreaParameter
from fgx.visualizing.plotting import BandPlot

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
style = AreaParameter(color=Color.from_name("seagreen"), alpha=0.3)
curve = LineParameter(color=Color.from_name("darkgreen"), linewidth=2.5)
plot = BandPlot(x, np.sin(x) - 0.4, np.sin(x) + 0.4, np.sin(x), style, curve)
plot.render_matplotlib(canvas)
canvas.save("band_plot.png")
