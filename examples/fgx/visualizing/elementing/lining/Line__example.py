"""One polyline."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.lining import Line, LineParameter
from fgx.visualizing.elementing.paneling import MatplotlibPanel

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
x = np.linspace(0.0, 6.0, 60)
Line(x, np.sin(x), LineParameter(color=Color.from_name("navy"), linewidth=2.5)).render_matplotlib(
    panel
)
Line(x, np.cos(x), LineParameter(linestyle="--")).render_matplotlib(panel)
panel.save("line.png")
