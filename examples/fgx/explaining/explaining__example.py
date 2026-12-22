"""One feature, three answers: PDP, m-PDP and l-PDP of the same model on correlated data."""

from fgx.coring import ExplanationConfiguration, ExplanationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
x1 = NumericalFeatureConfiguration.from_default(data, "x1")
context = ExplanationContext(ExplanationConfiguration(base, [x1]))  # explains x1 only

rows = [["ICE", "PDP"], ["m-ICE", "m-PDP"], ["l-PDP-std", "l-PDP"]]
plot = ExplanationGridPlot(context, rows, width=5.0)
plot.save("techniques.png")
