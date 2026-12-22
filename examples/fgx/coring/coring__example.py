"""From a model and its data to PDP, m-PDP and l-PDP: the same question, three localities."""

import pandas as pd

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.explaining.summarizing import ExplanationSummary1D
from fgx.mathing.randoming import RandomGenerator

# Correlated features: x2 follows x1, so "x1 high with x2 low" never happens in the data.
rng = RandomGenerator(0)
x1 = rng.uniform(0.0, 1.0, 300)
data = pd.DataFrame({"x1": x1, "x2": x1 + rng.normal(0.0, 0.05, 300)})


def model(frame: pd.DataFrame):
    """The model: the product of the two features."""
    return (frame["x1"] * frame["x2"]).to_numpy()  # the model answers anywhere


base = RegressionBaseConfiguration(model, data)
x1_values = NumericalFeatureConfiguration("x1", [0.1, 0.5, 0.9])
context = ExplanationContext(ExplanationConfiguration(base, [x1_values]))

for locality in ("uniform", "marginal", "kernel"):  # PDP, m-PDP, l-PDP
    curve = ExplanationSummary1D(context.generate(locality)).pdp_curve()
    print(f"{locality:9}", curve.y.round(3))
