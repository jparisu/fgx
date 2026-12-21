"""The probabilities the model gives to each class, as a violin or a box per class."""

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration("test")))
plot = ExplanationGridPlot(context, "island", ["class-violin", "class-box"], width=5.5)
plot.save("class_distribution.png")
