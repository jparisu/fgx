"""A matplotlib grid with its figure decorations: one legend, panel letters, column titles."""

import numpy as np

from fgx.visualizing.coloring import Color
from fgx.visualizing.composing import GridShape, MatplotlibFigureBuilder
from fgx.visualizing.elementing.lining import Line, LineParameter

x = np.linspace(0.0, 6.0, 50)
colors = [Color.from_name("teal"), Color.from_name("darkorange")]
grid = MatplotlibFigureBuilder().build(GridShape(rows=2, cols=2, figsize=(6.0, 4.0)))
for row in range(grid.rows()):
    for col in range(grid.cols()):
        wave = np.sin(x * (row + 1)) * (col + 1)
        grid.cell(row, col).draw(Line(x, wave, LineParameter(color=colors[row])))
    grid.cell(row, 0).add_color_legend([f"wave {row + 1}"], [colors[row]])
grid.gather_legend(0, 1)  # the legends of every cell, listed once in the top-right cell
grid.set_panel_labels(["a)", "b)"])
grid.set_column_titles(["small", "large"])
grid.save("matplotlib_panel_grid.png")
