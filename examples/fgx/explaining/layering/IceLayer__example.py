"""ICE curves of three localities: full curves, per-bin pieces, and local curves."""

from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot, IceLayer

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
for locality in ("uniform", "marginal", "kernel"):
    print(locality, "->", IceLayer(locality).style()["mode"])
layers = [IceLayer("uniform"), IceLayer("marginal"), IceLayer("kernel", {"max_width": 3.5})]
plot = ExplanationGridPlot.from_default(base, "x1", techniques=layers, width=5.0)
plot.save("ice.png")
