"""The common recipe of PDP, m-PDP and l-PDP: ICE curves, their weighted mean and a band."""

import matplotlib.pyplot as plt

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining.summarizing import ExplanationSummary1D
from fgx.explaining.techniquing import ExpectationTechnique, RenderRequest
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
x1 = NumericalFeatureConfiguration.from_default(data, "x1")
context = ExplanationContext(ExplanationConfiguration(base, [x1]))

# A technique of your own: any locality of the context, in your colours.
mine = ExpectationTechnique("kernel", ice_color="thistle", line_color="purple", band_color="plum")
summary = ExplanationSummary1D(context.generate(mine.locality_name()))
_, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
canvas = MatplotlibCanvas(ax)
mine.render(RenderRequest(summary=summary), canvas, "matplotlib")
canvas.save("my_technique.png")
