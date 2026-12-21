"""The paper's synthetic regression data, with the closed-form model that made the target."""

from fgx.datasetting import SyntheticRegressionDatasetAsset

asset = SyntheticRegressionDatasetAsset("correlation", n=300, rng=0)
print(asset.scenario(), asset.feature_dataframe().corr().round(2).to_dict())
builder = asset.model_builder()  # the true model, ready to explain
