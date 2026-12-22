"""Layers by name: one name, one layer of one locality, and rows that mix them."""

from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot, IceLayer
from fgx.explaining.layering import LayerRegistry

for name in ("PDP", "m-ICE", "l-PDP-std", "raw", "distribution"):
    layer = LayerRegistry.get(name)
    print(f"{name:>12}: {layer.label()}")

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
rows = [["raw", "PDP", "m-PDP", "l-PDP"], [IceLayer("kernel", {"alpha": 0.4}), "l-PDP"]]
ExplanationGridPlot.from_default(base, "x1", techniques=rows, width=5.0).save("layers.png")
