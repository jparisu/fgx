"""A plotly grid: cells drawn on their own, merged into one figure, then decorated."""

import numpy as np

from fgx.visualizing.composing import GridShape, PlotlyFigureBuilder
from fgx.visualizing.elementing.lining import Line

x = np.linspace(0.0, 6.0, 50)
grid = PlotlyFigureBuilder().build(GridShape(rows=1, cols=2, figsize=(7.0, 3.0)))
grid.cell(0, 0).draw(Line(x, np.sin(x)))
grid.cell(0, 1).draw(Line(x, np.cos(x)))
grid.set_column_titles(["sin", "cos"])
figure = grid.figure_panel().fig()
print(len(figure.data), "traces,", len(figure.layout.annotations), "titles")
