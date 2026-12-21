"""Predictions over a grid, one array per class of the model's output."""

import numpy as np

from fgx.coring.configuring.PredictionHyperPlane import PredictionHyperPlane
from fgx.mathing.dataholding import Grid

grid = Grid({"x": np.array([0.0, 1.0, 2.0])})
yes = np.array([0.2, 0.5, 0.9])
predictions = PredictionHyperPlane(grid, {"yes": yes, "no": 1 - yes})
print(predictions.class_names())
print(predictions.class_values("yes"), predictions.shape())  # each class over the grid
