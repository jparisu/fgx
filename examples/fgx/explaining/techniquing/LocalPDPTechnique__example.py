"""The l-PDP: rows weigh by how close they are, and the line thins where data is scarce."""

import matplotlib.pyplot as plt

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining.summarizing import ExplanationSummary1D
from fgx.explaining.techniquing import LocalPDPTechnique, RenderRequest
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
x1 = NumericalFeatureConfiguration.from_default(data, "x1")
context = ExplanationContext(ExplanationConfiguration(base, [x1]))

technique = LocalPDPTechnique()
print("locality:", technique.locality_name())
summary = ExplanationSummary1D(context.generate(technique.locality_name()))
_, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
canvas = MatplotlibCanvas(ax)
technique.render(RenderRequest(summary=summary), canvas, "matplotlib")
canvas.save("l_pdp.png")
