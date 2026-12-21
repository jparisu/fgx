"""A line that gets thinner where its weight is small: how the l-PDP shows little data."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.lining import WeightedWidthLine

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
widths = 0.4 + 4.0 * np.exp(-((x[1:] - 3.0) ** 2))  # one per segment
WeightedWidthLine(x, np.sin(x), widths).render_matplotlib(canvas)
canvas.save("weighted_width_line.png")
