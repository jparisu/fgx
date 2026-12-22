"""The scikit-learn iris dataset as an fgx classification dataset."""

from fgx.datasetting.classifying import IrisDatasetAsset

asset = IrisDatasetAsset()
print(asset.feature_dataframe().shape, asset.class_names())
print(asset.metadata().credit())
