"""A numerical feature to study: the values to try, spread over the data or chosen by hand."""

import pandas as pd

from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

data = pd.DataFrame({"temp": [2.0, 8.0, 15.0, 21.0, 30.0], "month": [1.0, 4.0, 7.0, 10.0, 12.0]})

temp = NumericalFeatureConfiguration.from_default(data, "temp", grid_size=5)  # spread over the data
print(temp.study_feature, temp.feature_values)
bins = NumericalFeatureConfiguration.from_default(data, "temp", n_bins=3)  # bin midpoints
print(bins.feature_values)
month = NumericalFeatureConfiguration("month", list(range(1, 13)))  # whole months
print(month.feature_values, month.encode([1, 12]))
