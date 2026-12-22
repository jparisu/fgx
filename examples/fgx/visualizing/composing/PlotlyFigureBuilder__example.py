"""The same grid on plotly: every cell is merged into one interactive figure."""

import numpy as np

from fgx.visualizing.composing import GridShape, PlotlyFigureBuilder
from fgx.visualizing.elementing.lining import Line

x = np.linspace(0.0, 6.0, 60)
grid = PlotlyFigureBuilder().build(GridShape(rows=1, cols=2))
Line(x, np.sin(x)).render_plotly(grid.cell(0, 0))
Line(x, np.cos(x)).render_plotly(grid.cell(0, 1))
figure = grid.figure_panel().fig()  # merges the cells
print(len(figure.data), "traces, on axes", [trace.xaxis for trace in figure.data])
