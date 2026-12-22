"""One marker."""

import matplotlib.pyplot as plt

from fgx.visualizing.elementing.paneling import MatplotlibPanel
from fgx.visualizing.elementing.pointing import Point, PointParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
Point(1.0, 2.0, PointParameter(marker="o", size=12)).render_matplotlib(panel)
Point(2.0, 1.0, PointParameter(marker="s", size=12)).render_matplotlib(panel)
panel.save("point.png")
