"""A categorical feature to study: its categories and the code of each one."""

import pandas as pd

from fgx.coring.configuring.featuring import CategoricalFeatureConfiguration

data = pd.DataFrame({"season": ["winter", "spring", "summer", "summer", "fall"]})
season = CategoricalFeatureConfiguration.from_default(data, "season")
print(season.feature_values, season.n_categories)
print(season.encode(["summer", "winter", "monsoon"]))  # the code of each value; -1 if unknown
