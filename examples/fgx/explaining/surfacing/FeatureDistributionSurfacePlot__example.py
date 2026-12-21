"""The whole distribution of the predictions at each value of a feature, as a 3D ridgeline."""

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining.surfacing import FeatureDistributionSurfacePlot

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
context = ExplanationContext(ConfigurationContext(base))
plot = FeatureDistributionSurfacePlot(context, "x1", technique="l-PDP", width=5.5, height=4.5)
plot.save("surface.png")
