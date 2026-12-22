"""Per island, the predicted probability of every species: violins or boxes."""

from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder
from fgx.explaining import Canvas, ClassDistributionLayer

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()
base = pipeline.base_configuration("test")
for kind in ("violin", "box"):
    layer = ClassDistributionLayer({"kind": kind})
    Canvas.from_default(base, "island", layer).save(f"class_{kind}.png", width=4.8, height=3.0)
