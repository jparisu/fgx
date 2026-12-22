"""One context for a model, its data and the studied features; it explains with any locality."""

import pandas as pd

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

data = pd.DataFrame({"x1": [0.0, 0.5, 1.0], "x2": [1.0, 2.0, 3.0]})
base = RegressionBaseConfiguration(lambda frame: (frame["x1"] + frame["x2"]).to_numpy(), data)
x1 = NumericalFeatureConfiguration.from_default(data, "x1", grid_size=4)  # the feature to study
context = ExplanationContext(ExplanationConfiguration(base, [x1]))

explanation = context.generate("kernel")  # the l-PDP locality
print(explanation.predictions.grid().keys())  # one axis per studied feature, plus the rows
print(explanation.predictions.shape(), explanation.weights.shape())
