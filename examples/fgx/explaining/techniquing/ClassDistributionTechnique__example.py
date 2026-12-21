"""The probabilities the model gives to each class, as a violin or a box per class."""

from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
base = pipeline.base_configuration("test")
plot = ExplanationGridPlot.from_default(
    base, "island", techniques=["class-violin", "class-box"], width=5.5
)
plot.save("class_distribution.png")
