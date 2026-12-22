"""An explanation summed up along one feature: the curve, its spread and how much data backs it."""

import pandas as pd

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.explaining.summarizing import ExplanationSummary1D
from fgx.mathing.randoming import RandomGenerator

rng = RandomGenerator(0)
data = pd.DataFrame({"x": rng.normal(0.0, 1.0, 200), "z": rng.normal(0.0, 1.0, 200)})
base = RegressionBaseConfiguration(lambda frame: (frame["x"] ** 2 + frame["z"]).to_numpy(), data)
x = NumericalFeatureConfiguration("x", [-3.0, 0.0, 3.0])
explanation = ExplanationContext(ExplanationConfiguration(base, [x])).generate("kernel")
summary = ExplanationSummary1D(explanation)  # the only studied feature, x, is the x axis

print(summary.pdp_curve().y.round(2))  # the l-PDP
band = summary.band("std", k=1.0)  # one standard deviation around it
print(band.lower.round(2), band.upper.round(2))
print(summary.reliability().round(2))  # little data at -3 and 3
print(summary.ice_curves().curves.shape)  # one curve per row
