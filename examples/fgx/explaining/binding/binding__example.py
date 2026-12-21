"""What the rows and columns of a figure stand for: techniques, features or datasets."""

from fgx.explaining.binding import DatasetDimension, FeatureDimension, TechniqueDimension

for dimension in (
    TechniqueDimension(["PDP", "l-PDP"]),
    FeatureDimension(["temp", "hum", "mnth"]),
    DatasetDimension(["train", "test"]),
):
    print(dimension.kind(), dimension.size(), dimension.entries())
