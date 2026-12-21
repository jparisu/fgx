"""One way to prepare data for every front end: missing values, split, fit, score, export."""

from fgx.datasetting import DatasetPipeline, PenguinsDatasetAsset, SklearnModelBuilder

builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()

print(pipeline.is_fitted(), len(pipeline.train_features()), len(pipeline.test_features()))
print("test accuracy:", round(pipeline.test_score(), 3))
base = pipeline.base_configuration("test")  # explain the model on the rows it never saw
print(base.classes(), len(base.get_real_predictions()["Adelie"]))
