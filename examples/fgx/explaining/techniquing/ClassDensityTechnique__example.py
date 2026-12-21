"""How many rows of each class at each value: the data behind a class explanation."""

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration("test")))
plot = ExplanationGridPlot(context, "bill_length_mm", ["class-dist"], width=5.0)
plot.save("class_density.png")
