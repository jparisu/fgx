"""The weights of every grid point against every real row, for each named locality."""

import pandas as pd

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.LocalityContext import LocalityContext

data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
base = RegressionBaseConfiguration(lambda frame: frame["x"].to_numpy(), data)
configuration = ConfigurationContext(base, [NumericalFeatureConfiguration("x", [0.0, 3.0])])
localities = LocalityContext(configuration)

print(localities.reference_points().ravel(), localities.grid_points().ravel())
for name in ("uniform", "marginal", "kernel"):
    weights = localities.diagonal_weights(name)  # grid value x row
    print(f"{name:9}", weights.reduce("dataset_index", "sum")[0], weights.shape())
