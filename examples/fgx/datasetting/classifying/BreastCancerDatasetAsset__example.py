"""The scikit-learn breast cancer dataset as an fgx classification dataset."""

from fgx.datasetting.classifying import BreastCancerDatasetAsset

asset = BreastCancerDatasetAsset()
print(asset.feature_dataframe().shape, asset.class_names())
print(asset.metadata().credit())
