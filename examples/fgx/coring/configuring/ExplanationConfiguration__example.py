"""The virtual dataset: every real row with every value to try, and the localities to weigh it."""

import pandas as pd

from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

data = pd.DataFrame({"temp": [10.0, 20.0], "hum": [0.3, 0.8]})
base = RegressionBaseConfiguration(lambda frame: frame["temp"].to_numpy(), data)
configuration = ExplanationConfiguration(
    base, [NumericalFeatureConfiguration("temp", [0.0, 15.0, 30.0])]
)

print(configuration.features_to_study(), configuration.non_study_features())
print(configuration.virtual_dataframe())  # 3 values x 2 rows; hum keeps each row's own value
print(configuration.get_grid().keys(), configuration.get_grid().shape())
print(list(configuration.locality_configurations))  # the three default localities
