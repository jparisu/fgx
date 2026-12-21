"""Several elements drawn as one, in order."""

import matplotlib.pyplot as plt
import numpy as np

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.grouping import Collection
from fgx.visualizing.elementing.lining import Line
from fgx.visualizing.elementing.pointing import Scatter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
x = np.linspace(0.0, 6.0, 13)
plot = Collection([Line(x, np.sin(x)), Scatter(x, np.sin(x))])
plot.render_matplotlib(canvas)
canvas.save("collection.png")
