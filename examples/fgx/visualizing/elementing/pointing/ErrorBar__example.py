"""Points with their uncertainty."""

import matplotlib.pyplot as plt

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.pointing import ErrorBar, ErrorBarParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
ErrorBar(
    [1.0, 2.0, 3.0], [2.0, 2.6, 2.2], yerr=[0.2, 0.4, 0.3], params=ErrorBarParameter(capsize=4)
).render_matplotlib(canvas)
canvas.save("error_bar.png")
