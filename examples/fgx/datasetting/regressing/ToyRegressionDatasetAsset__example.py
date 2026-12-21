"""A small generated regression dataset: three features, a known function and optional noise."""

from fgx.datasetting.regressing import ToyRegressionDatasetAsset

toy = ToyRegressionDatasetAsset(n=200, rng=0, corr=0.8, noise=0.1)
print(toy.feature_dataframe().corr().round(2))
print(toy.target_series().describe().round(2).to_dict())
