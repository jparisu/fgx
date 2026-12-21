"""PDP, m-PDP and l-PDP in one panel: where they part, the PDP averages impossible rows."""

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
context = ExplanationContext(ConfigurationContext(base))
ExplanationGridPlot(context, "x1", ["all"], width=5.0).save("all.png")  # its name in a figure
