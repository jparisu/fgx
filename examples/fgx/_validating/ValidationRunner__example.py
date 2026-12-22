"""Runs a validation fold by fold and returns one report per configuration."""

import pandas as pd

from fgx._validating import ValidationConfiguration, ValidationRunner
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import UniformLocality

data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "z": [1.0, 1.0, 5.0, 5.0]})
base = RegressionBaseConfiguration(lambda frame: (frame["x"] + frame["z"]).to_numpy(), data)
x = NumericalFeatureConfiguration("x", [0.0, 1.0, 2.0, 3.0])
configuration = ValidationConfiguration(base, UniformLocality(), [x], k=-1, statistic="mean")

(report,) = ValidationRunner().run(configuration)
print(type(report).__name__, report.n_points, "held-out rows")
print("explained", report.explanation_values().round(2))  # uniform: the average of the others
print("model    ", report.actual_values())
