"""A figure of a fitted model: techniques in rows, features in columns, the data below."""

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration("test")))

plot = ExplanationGridPlot(
    context,
    ["temp", "hum", "mnth"],
    ["PDP", "l-PDP"],
    cyclic_features={"mnth": 12},
    width=9.0,
)
plot.save("bike_sharing.png")
