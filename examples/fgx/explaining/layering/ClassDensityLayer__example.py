"""Where each predicted class lives along a feature: one density per class."""

from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import Canvas

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
base = pipeline.base_configuration("test")
Canvas.from_default(base, "bill_length_mm", "class-dist").save(
    "class_density.png", width=4.8, height=3.0
)
Canvas.from_default(base, "island", "class-dist").save("class_density_island.png", width=4.8)
