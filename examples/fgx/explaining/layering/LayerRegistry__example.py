"""The standard layer names, and a name of your own for a layer with its own look."""

from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import Canvas, MeanLayer
from fgx.explaining.layering import LayerRegistry, build_default_registry

print("names:", ", ".join(LayerRegistry.keys()))
print("aliases of l-PDP:", LayerRegistry.aliases("l-PDP"))

registry = build_default_registry()
registry.register("red-PDP", MeanLayer("uniform", {"color": "crimson", "linewidth": 4.0}))
data = SyntheticRegressionDatasetAsset("uniform", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
Canvas.from_default(base, "x1", ["ICE", "red-PDP"], registry=registry).save(
    "registry.png", width=4.8, height=3.0
)
