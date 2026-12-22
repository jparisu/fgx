"""The spread of the predictions around the l-PDP: one and two weighted std."""

from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import BandLayer, Canvas

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
canvas = Canvas.from_default(base, "x1", [BandLayer("kernel"), "l-PDP"])
canvas.save("band.png", width=4.8, height=3.0)
minmax = Canvas(canvas.context(), ["l-PDP-std", "l-PDP"], band_mode="minmax")
minmax.save("band_minmax.png", width=4.8, height=3.0)
