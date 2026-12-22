"""One figure from names: the l-PDP over its l-ICE curves, alone or in a figure of your own."""

import matplotlib.pyplot as plt

from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import Canvas

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)

canvas = Canvas.from_default(base, "x1", ["l-ICE", "l-PDP"])
canvas.save("canvas.png", width=4.8, height=3.0)
print("drawn:", canvas.label())

# The same canvas in a figure of your own, next to the PDP; the explanation is there too.
figure, (left, right) = plt.subplots(1, 2, figsize=(8.0, 3.0), layout="constrained")
canvas.draw(left)
Canvas(canvas.context(), ["ICE", "PDP"]).draw(right)
figure.savefig("canvas_in_my_figure.png")
explanation = canvas.context().generate("kernel")
print("l-PDP explanation grid:", explanation.predictions.grid().keys())
