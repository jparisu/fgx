"""One feature, three answers: PDP, m-PDP and l-PDP of the same model on correlated data."""

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
context = ExplanationContext(ConfigurationContext(base))

plot = ExplanationGridPlot(context, "x1", ["PDP", "m-PDP", "l-PDP-std"], width=5.0)
plot.save("techniques.png")
