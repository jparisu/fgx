"""The built grid: the canvas of each cell, the distribution row, and one export for all."""

import numpy as np

from fgx.visualizing.composing import GridShape, MatplotlibFigureBuilder
from fgx.visualizing.elementing.histograming import Histogram
from fgx.visualizing.elementing.pointing import Scatter

x = np.linspace(0.0, 1.0, 40) ** 2
shape = GridShape(rows=1, cols=1, distribution_row=True, figsize=(4.4, 3.2))
grid = MatplotlibFigureBuilder().build(shape)
Scatter(x, np.sqrt(x)).render_matplotlib(grid.cell(0, 0))
Histogram(x, bins=8).render_matplotlib(grid.distribution_cell(0))
grid.save("panel_grid.png")
print(len(grid.to_bytes("svg")) > 0)
