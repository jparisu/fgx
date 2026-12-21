"""The Palmer penguins: three species told apart by their bills, flippers, mass and island."""

from fgx.datasetting import PenguinsDatasetAsset

penguins = PenguinsDatasetAsset()
print(penguins.feature_dataframe().head(3))
print(penguins.class_names(), penguins.metadata().categorical_features)
