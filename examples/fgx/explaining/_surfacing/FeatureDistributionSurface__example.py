"""The drawing behind the surface plot: an explanation and its summary, onto a 3D canvas."""

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining._surfacing import FeatureDistributionSurface
from fgx.explaining.summarizing import ExplanationSummary1D
from fgx.visualizing._surfacing import SurfaceFigureBuilder

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
x1 = NumericalFeatureConfiguration.from_default(data, "x1", grid_size=30)
explanation = ExplanationContext(ExplanationConfiguration(base, [x1])).generate("kernel")
summary = ExplanationSummary1D(explanation)

canvas = SurfaceFigureBuilder().build("matplotlib", figsize=(5.5, 4.5))
raw_x, raw_y = data["x1"].to_numpy(), toy_regression_model(data)
FeatureDistributionSurface().render(explanation, summary, raw_x, raw_y, canvas, "matplotlib")
canvas.save("surface.png")
