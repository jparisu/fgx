"""A plotly figure behind the same panel contract: the same elements, interactive."""

import plotly.graph_objects as go

from fgx.visualizing.elementing.lining import Line
from fgx.visualizing.elementing.paneling import PlotlyPanel

panel = PlotlyPanel(go.Figure())
Line([0.0, 1.0, 2.0], [0.0, 1.0, 0.5]).render_plotly(panel)
print([type(trace).__name__ for trace in panel.fig().data])
print(panel.to_bytes("html")[:15])
