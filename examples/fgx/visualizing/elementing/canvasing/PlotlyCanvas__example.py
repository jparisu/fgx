"""A plotly figure behind the same canvas contract: the same elements, interactive."""

import plotly.graph_objects as go

from fgx.visualizing.elementing.canvasing import PlotlyCanvas
from fgx.visualizing.elementing.lining import Line

canvas = PlotlyCanvas(go.Figure())
Line([0.0, 1.0, 2.0], [0.0, 1.0, 0.5]).render_plotly(canvas)
print([type(trace).__name__ for trace in canvas.fig().data])
print(canvas.to_bytes("html")[:15])
