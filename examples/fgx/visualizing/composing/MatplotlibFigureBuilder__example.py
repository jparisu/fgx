"""A grid of panels on matplotlib, each one a canvas to draw on."""

import numpy as np

from fgx.visualizing.composing import GridShape, MatplotlibFigureBuilder
from fgx.visualizing.elementing.lining import Line

x = np.linspace(0.0, 6.0, 60)
grid = MatplotlibFigureBuilder().build(GridShape(rows=1, cols=2, figsize=(6.0, 2.6)))
Line(x, np.sin(x)).render_matplotlib(grid.cell(0, 0))
Line(x, np.cos(x)).render_matplotlib(grid.cell(0, 1))
grid.save("grid.png")
