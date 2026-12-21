"""How many rows of each class at each value: the data behind a class explanation."""

from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
base = pipeline.base_configuration("test")
plot = ExplanationGridPlot.from_default(
    base, "bill_length_mm", techniques=["class-dist"], width=5.0
)
plot.save("class_density.png")
