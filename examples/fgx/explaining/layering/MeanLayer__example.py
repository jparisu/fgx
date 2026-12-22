"""The PDP of three localities in one panel: PDP, m-PDP (per bin) and l-PDP."""

from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import Canvas, MeanLayer

data = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = RegressionBaseConfiguration(toy_regression_model, data)
means = [MeanLayer("uniform"), MeanLayer("marginal"), MeanLayer("kernel")]
for mean in means:
    print(mean.label(), mean.style()["color"])
Canvas.from_default(base, "x1", ["raw", *means]).save("means.png", width=4.8, height=3.0)
