"""An explanation summed up over two studied features at once: one value per pair of values."""

import pandas as pd

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.explaining.summarizing import ExplanationSummary
from fgx.mathing.randoming import RandomGenerator

rng = RandomGenerator(0)
data = pd.DataFrame(
    {
        "x": rng.uniform(0.0, 1.0, 200),
        "y": rng.uniform(0.0, 1.0, 200),
        "z": rng.normal(0.0, 0.1, 200),  # not studied: it spreads the predictions
    }
)
base = RegressionBaseConfiguration(
    lambda frame: (frame["x"] * frame["y"] + frame["z"]).to_numpy(), data
)
features = [
    NumericalFeatureConfiguration("x", [0.0, 0.5, 1.0]),
    NumericalFeatureConfiguration("y", [0.0, 1.0]),
]
explanation = ExplanationContext(ExplanationConfiguration(base, features)).generate("kernel")
summary = ExplanationSummary(explanation)

print(summary.grid().keys())  # the studied features: one axis each
print(summary.pdp()._values.round(2))  # the 2-D l-PDP, x by y
lower, upper = summary.band("std", k=1.0)  # one standard deviation around it
print(lower._values.round(2), upper._values.round(2))
print(summary.reliability()._values.round(2))  # how much data backs each pair
