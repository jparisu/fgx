"""From a bundled dataset to what coring explains: load, split, fit, score, export."""

from fgx.datasetting import DatasetPipeline, SklearnModelBuilder, load_dataset

dataset = load_dataset("bike_sharing")
builder = SklearnModelBuilder.from_preset("random_forest", "regression", rng=0)
pipeline = DatasetPipeline(dataset, builder, test_size=1 / 3, rng=0).fit()

print(dataset.name(), dataset.feature_dataframe().shape, "target:", dataset.target_column())
print(len(pipeline.train_features()), "rows to train,", len(pipeline.test_features()), "to test")
print("test R2:", round(pipeline.test_score(), 3))
base = pipeline.base_configuration()  # the model and its data, ready for coring
print(type(base).__name__, base.features()[:4])
