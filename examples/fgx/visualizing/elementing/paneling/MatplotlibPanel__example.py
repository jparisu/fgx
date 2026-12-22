"""Matplotlib axes behind the panel every element draws on; its files are reproducible."""

import matplotlib.pyplot as plt

from fgx.visualizing.elementing.lining import Line
from fgx.visualizing.elementing.paneling import MatplotlibPanel

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
panel = MatplotlibPanel(ax)
Line([0.0, 1.0, 2.0], [0.0, 1.0, 0.5]).render_matplotlib(panel)
panel.ax().set_title("the axes are still yours")
panel.save("panel.png")
print(panel.to_bytes("svg") == panel.to_bytes("svg"))
