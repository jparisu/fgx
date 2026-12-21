"""A regression model and its reference data, with the model's output named by its target."""

import pandas as pd

from fgx.coring.configuring.basing import RegressionBaseConfiguration

data = pd.DataFrame({"x1": [1.0, 2.0], "x2": [3.0, 4.0]})
base = RegressionBaseConfiguration(lambda frame: (frame["x1"] * frame["x2"]).to_numpy(), data)
print(base.features(), base.classes())
print(base.predict(data))  # predictions keyed by target name
print(base.get_real_predictions())  # the same, for the reference data, cached
