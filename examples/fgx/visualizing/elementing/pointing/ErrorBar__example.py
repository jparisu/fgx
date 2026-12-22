"""Points with their uncertainty."""

import matplotlib.pyplot as plt

from fgx.visualizing.elementing.paneling import MatplotlibPanel
from fgx.visualizing.elementing.pointing import ErrorBar, ErrorBarParameter

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
ErrorBar(
    [1.0, 2.0, 3.0], [2.0, 2.6, 2.2], yerr=[0.2, 0.4, 0.3], params=ErrorBarParameter(capsize=4)
).render_matplotlib(panel)
panel.save("error_bar.png")
