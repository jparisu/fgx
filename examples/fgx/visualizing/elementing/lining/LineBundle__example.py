"""Many polylines as one artist: fast enough for hundreds of ICE curves."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.lining import LineBundle, LineParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 60)
curves = [(x, np.sin(x + shift)) for shift in np.linspace(0.0, 1.5, 40)]
LineBundle(curves, LineParameter(color=Color.from_name("steelblue"), alpha=0.3)).render_matplotlib(
    canvas
)
canvas.save("line_bundle.png")
