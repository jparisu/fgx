"""Areas stacked on one another: class probabilities that add up to one."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.spanning import StackedArea

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
first = 1.0 / (1.0 + np.exp(x - 2.0))
second = (1.0 - first) * 0.6
StackedArea(x, [first, second, 1.0 - first - second], labels=["a", "b", "c"]).render_matplotlib(
    canvas
)
canvas.save("stacked_area.png")
