"""A categorical feature to study: its categories, their codes and the smoothing across them."""

import pandas as pd

from fgx.coring.configuring.featuring import CategoricalFeatureConfiguration

data = pd.DataFrame({"season": ["winter", "spring", "summer", "summer", "fall"]})
season = CategoricalFeatureConfiguration.from_default(data, "season")
print(season.feature_values, season.n_categories, season.smoothing)
print(season.encode(["summer", "winter"]))  # the code of each value
