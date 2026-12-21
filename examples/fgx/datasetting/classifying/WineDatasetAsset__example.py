"""The scikit-learn wine dataset as an fgx classification dataset."""

from fgx.datasetting.classifying import WineDatasetAsset

asset = WineDatasetAsset()
print(asset.feature_dataframe().shape, asset.class_names())
print(asset.metadata().credit())
