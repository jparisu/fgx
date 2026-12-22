"""Choose how an explanation weighs the real rows: the defaults, or your own localities."""

import pandas as pd

from fgx.coring import ExplanationConfiguration, ExplanationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.configuring.localiting import LocalityConfiguration, default_localities
from fgx.mathing.localiting.kerneling import UniformKernel

data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0]})
base = RegressionBaseConfiguration(lambda frame: frame["x"].to_numpy() ** 2, data)
x = NumericalFeatureConfiguration("x", [0.0, 2.0, 4.0])

localities = default_localities(data, [x])
localities["box"] = LocalityConfiguration.from_kernel(data, [x], kernel=UniformKernel)
context = ExplanationContext(ExplanationConfiguration(base, [x], localities))

for name in ("uniform", "kernel", "box"):
    weights = context.weights(name)  # grid value x row
    print(f"{name:7}", weights.reduce("dataset_index", "sum")._values.round(3))
