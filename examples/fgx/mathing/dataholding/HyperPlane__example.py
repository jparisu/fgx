"""Values of a function over a grid, read by index and reduced along one axis."""

import numpy as np

from fgx.mathing.dataholding import Grid, HyperPlane

grid = Grid({"temp": np.array([10.0, 20.0, 30.0]), "hum": np.array([0.2, 0.8])})
hp = HyperPlane.from_function(grid, lambda temp, hum: temp * (1 - hum))

print(hp.shape(), hp[2, 0])
by_temp = hp.reduce("hum", "mean")
print(by_temp.grid().keys(), by_temp[0], by_temp[2])
