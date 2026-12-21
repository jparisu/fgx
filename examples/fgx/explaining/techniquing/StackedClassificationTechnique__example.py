"""The probability of every class, stacked: with the PDP's locality or the l-PDP's."""

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import ExplanationGridPlot

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
context = ExplanationContext(ConfigurationContext(pipeline.base_configuration("test")))
techniques = ["PDP-class", "l-PDP-class"]
ExplanationGridPlot(context, "flipper_length_mm", techniques, width=5.0).save("stacked.png")
