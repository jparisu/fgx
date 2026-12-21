"""A cloud of markers; each one may have its own size."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.mathing.randoming import RandomGenerator
from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.pointing import Scatter, ScatterParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
rng = RandomGenerator(0)
x, y = rng.normal(0.0, 1.0, 80), rng.normal(0.0, 1.0, 80)
style = ScatterParameter(color=Color.from_name("steelblue"), alpha=0.6, sizes=20 + 60 * np.abs(y))
Scatter(x, y, style).render_matplotlib(canvas)
canvas.save("scatter.png")
