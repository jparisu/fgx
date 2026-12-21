"""A line that fades where its weight is small."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.lining import WeightedOpacityLine, WeightedOpacityLineParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
weights = np.exp(-((x[1:] - 3.0) ** 2))  # one per segment
WeightedOpacityLine(
    x, np.sin(x), weights, WeightedOpacityLineParameter(linewidth=3)
).render_matplotlib(canvas)
canvas.save("weighted_opacity_line.png")
