"""Matplotlib axes behind the canvas every element draws on; its files are reproducible."""

import matplotlib.pyplot as plt

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas
from fgx.visualizing.elementing.lining import Line

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
canvas = MatplotlibCanvas(ax)
Line([0.0, 1.0, 2.0], [0.0, 1.0, 0.5]).render_matplotlib(canvas)
canvas.ax().set_title("the axes are still yours")
canvas.save("canvas.png")
print(canvas.to_bytes("svg") == canvas.to_bytes("svg"))
