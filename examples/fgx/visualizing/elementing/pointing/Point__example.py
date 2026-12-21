"""One marker."""

import matplotlib.pyplot as plt

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.pointing import Point, PointParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
Point(1.0, 2.0, PointParameter(marker="o", size=12)).render_matplotlib(canvas)
Point(2.0, 1.0, PointParameter(marker="s", size=12)).render_matplotlib(canvas)
canvas.save("point.png")
