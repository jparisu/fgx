"""The paper's synthetic classification data, with the closed-form model that made the labels."""

from fgx.datasetting import SyntheticClassificationDatasetAsset

asset = SyntheticClassificationDatasetAsset("non_uniform_x2", n=200, rng=0)
print(asset.scenario(), asset.feature_dataframe().shape, asset.class_names())
print(asset.target_series().value_counts().to_dict())
builder = asset.model_builder()  # the true model, ready to explain
