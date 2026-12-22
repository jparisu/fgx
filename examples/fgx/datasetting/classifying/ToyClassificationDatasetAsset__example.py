"""A small generated classification dataset: three features, a threshold on a known function."""

from fgx.datasetting.classifying import ToyClassificationDatasetAsset

toy = ToyClassificationDatasetAsset(n=200, rng=0, corr=0.6, threshold=0.0)
print(toy.feature_dataframe().corr().round(2))  # x1 and x2 correlated
print(toy.target_series().value_counts().to_dict())
