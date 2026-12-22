"""Daily bike rentals in Washington D.C.: weather and calendar against the number of rentals."""

from fgx.datasetting import BikeSharingDatasetAsset

bikes = BikeSharingDatasetAsset()
print(bikes.feature_dataframe().columns.tolist())
print(bikes.metadata().cyclic_features)  # month and weekday wrap around
small = BikeSharingDatasetAsset(features=["temp", "hum", "mnth"])  # a subset of the features
print(small.feature_dataframe().shape)
