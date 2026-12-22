"""A figure of a fitted model: rows of techniques, features in columns, the data below."""

from fgx.datasetting import BikeSharingDatasetAsset, DatasetPipeline, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=0).fit()

# One default explanation context per feature; mnth wraps around. Each row is drawn in
# one cell: the PDP over its ICE curves, then the l-PDP over its spread band.
plot = ExplanationGridPlot.from_default(
    pipeline.base_configuration("test"),
    ["temp", "hum", "mnth"],
    cyclic_features={"mnth": 12},
    techniques=[["ICE", "PDP"], ["l-PDP-std", "l-PDP"]],
    width=9.0,
)
plot.save("bike_sharing.png")
print("rows:", [plot.canvas(row, 0).label() for row in range(2)])
print("cell (1, 2):", plot.canvas(1, 2).label(), "of", plot.canvas(1, 2).feature())
