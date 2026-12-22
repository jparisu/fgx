"""What fgx records about a dataset: where it comes from, its license and its column roles."""

from fgx.datasetting import BikeSharingDatasetAsset

metadata = BikeSharingDatasetAsset.METADATA
print(metadata.name, "|", metadata.license)
print("categorical:", metadata.categorical_features)
print("cyclic:", dict(metadata.cyclic_features))
print(metadata.credit())  # a short attribution for user interfaces
