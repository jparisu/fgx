"""The feature in the data: its histogram and rug, its density, and the l-PDP's K line."""

from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import Canvas, DistributionLayer

data = SyntheticRegressionDatasetAsset("non_uniform_x1", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
layer = DistributionLayer(params={"pdf": True, "reliability": True})
print("K line units:", layer.style()["reliability_units"])
Canvas.from_default(base, "x1", layer).save("distribution.png", width=4.8, height=3.0)
