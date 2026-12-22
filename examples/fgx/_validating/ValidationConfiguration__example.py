"""The settings of one validation run, checked when they are created."""

import pandas as pd

from fgx._validating import ValidationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import UniformLocality

data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
base = RegressionBaseConfiguration(lambda frame: frame["x"].to_numpy(), data)
settings = {
    "base_configuration": base,
    "locality": UniformLocality(),
    "feature_configurations": [NumericalFeatureConfiguration("x", [0.0, 1.0, 2.0, 3.0])],
}

leave_one_out = ValidationConfiguration(**settings, k=-1, statistic="mean")
print(leave_one_out.k, leave_one_out.statistic, leave_one_out.nn_k_values)
try:
    ValidationConfiguration(**settings, k=0, statistic="mean")
except ValueError as error:
    print("ValueError:", error)
