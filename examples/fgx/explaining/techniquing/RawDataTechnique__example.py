"""The model's predictions on the real rows: what the curves should agree with."""

import matplotlib.pyplot as plt

from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining.techniquing import RawDataTechnique, RenderRequest
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
request = RenderRequest(raw_x=data["x1"].to_numpy(), raw_y=toy_regression_model(data))
_, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
canvas = MatplotlibCanvas(ax)
RawDataTechnique().render(request, canvas, "matplotlib")
canvas.save("raw.png")
