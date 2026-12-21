"""One element, two backends: the same data and style on matplotlib and on plotly."""

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas
from fgx.visualizing.elementing.lining import Line, LineParameter

x = np.linspace(0.0, 6.0, 60)
line = Line(x, np.sin(x), LineParameter(color=Color.from_name("teal"), linewidth=2.5))

_, ax = plt.subplots(figsize=(4.4, 2.8), layout="constrained")
matplotlib_canvas = MatplotlibCanvas(ax)
line.render_matplotlib(matplotlib_canvas)
matplotlib_canvas.save("matplotlib.png")

plotly_canvas = PlotlyCanvas(go.Figure())
line.render_plotly(plotly_canvas)
trace = plotly_canvas.fig().data[0]
print(type(trace).__name__, trace.line.color, len(trace.x), "points")
