"""The region between two curves, under a name that says so."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.spanning import AreaBetweenCurve, AreaParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
AreaBetweenCurve(x, np.sin(x), np.cos(x), AreaParameter(alpha=0.4)).render_matplotlib(canvas)
canvas.save("area_between_curve.png")
