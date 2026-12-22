"""The model prediction of every row, at its feature value."""

from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import Canvas, PointsLayer

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
layer = PointsLayer({"size": 10.0, "alpha": 0.6})
print(layer.style())
Canvas.from_default(base, "x1", layer).save("points.png", width=4.8, height=3.0)
