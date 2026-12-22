"""An explanation: predictions and weights on one grid, sliced by row, grid value or class."""

import pandas as pd

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
base = RegressionBaseConfiguration(lambda frame: (2 * frame["x"]).to_numpy(), data)
grid = NumericalFeatureConfiguration("x", [0.0, 1.5, 3.0])
explanation = ExplanationContext(ExplanationConfiguration(base, [grid])).generate("kernel")

print(explanation.predictions.shape())  # 3 grid values x 4 rows
one_row = explanation.for_point(1)  # the ICE of row 1: its prediction at every grid value
print(one_row.predictions.shape())
one_value = explanation.for_grid_point(2)  # every row at x = 3.0: its predictions and weights
print(one_value.predictions.shape())
print(explanation.normalization_factor().shape())  # summed weight at each grid value
