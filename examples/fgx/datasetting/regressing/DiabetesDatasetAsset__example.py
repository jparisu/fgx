"""The scikit-learn diabetes dataset as an fgx regression dataset."""

from fgx.datasetting.regressing import DiabetesDatasetAsset

asset = DiabetesDatasetAsset()
print(asset.feature_dataframe().shape, asset.target_column())
print(asset.metadata().credit())
