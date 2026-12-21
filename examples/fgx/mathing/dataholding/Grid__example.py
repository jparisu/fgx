"""A grid of two named axes: its size, one axis, and the coordinates of one point."""

import numpy as np

from fgx.mathing.dataholding import Grid

grid = Grid({"temp": np.array([10.0, 20.0, 30.0]), "hum": np.array([0.2, 0.8])})

print(grid.dim(), grid.shape(), grid.keys())
print(grid["temp"])
print(grid.point(2, 0))
