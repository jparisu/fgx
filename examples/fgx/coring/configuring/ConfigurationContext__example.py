"""The virtual dataset: every real row with every value to try for the studied features."""

import pandas as pd

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

data = pd.DataFrame({"temp": [10.0, 20.0], "hum": [0.3, 0.8]})
base = RegressionBaseConfiguration(lambda frame: frame["temp"].to_numpy(), data)
context = ConfigurationContext(base, [NumericalFeatureConfiguration("temp", [0.0, 15.0, 30.0])])

print(context.features_to_study(), context.non_study_features())
print(context.virtual_dataframe())  # 3 values x 2 rows; hum keeps each row's own value
print(context.get_grid().keys(), context.get_grid().shape())
