"""A numerical feature to study: the values to try, its kernel, and whether it wraps around."""

import pandas as pd

from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

data = pd.DataFrame({"temp": [2.0, 8.0, 15.0, 21.0, 30.0], "month": [1.0, 4.0, 7.0, 10.0, 12.0]})

temp = NumericalFeatureConfiguration.from_default(data, "temp", n_points=5)  # spread over the data
print(temp.study_feature, temp.feature_values)
month = NumericalFeatureConfiguration(
    "month", list(range(1, 13)), period=12
)  # December next to January
print(month.period, month.kernel, month.bandwidth_factor)
narrow = NumericalFeatureConfiguration(
    "temp", [0.0, 30.0], kernel="epanechnikov", bandwidth_factor=0.5
)
print(narrow.kernel, narrow.bandwidth_factor)
