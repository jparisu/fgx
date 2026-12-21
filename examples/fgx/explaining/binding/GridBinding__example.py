"""Turns a cell of the figure into what to draw there: a technique, a feature and a dataset."""

from fgx.explaining.binding import FeatureDimension, GridBinding, TechniqueDimension

rows, cols = TechniqueDimension(["PDP", "l-PDP"]), FeatureDimension(["temp", "hum"])
grid = GridBinding(rows, cols, fixed={"dataset": "test"})  # the same dataset everywhere
print(grid.rows(), "x", grid.cols(), grid.row_labels(), grid.col_labels())
print(grid.coordinate(1, 0))
