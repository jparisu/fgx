"""A figure of a fitted model: techniques in rows, features in columns, the data below."""

from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()

# One default explanation context per feature; mnth wraps around.
plot = ExplanationGridPlot.from_default(
    pipeline.base_configuration("test"),
    ["temp", "hum", "mnth"],
    cyclic_features={"mnth": 12},
    techniques=["PDP", "l-PDP"],
    width=9.0,
)
plot.save("bike_sharing.png")
