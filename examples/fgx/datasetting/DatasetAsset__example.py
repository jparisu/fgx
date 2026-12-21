"""One supervised dataset: its features, its target and what kind of problem it is."""

import pandas as pd

from fgx.datasetting import DatasetAsset

features = pd.DataFrame({"temp": [10.0, 20.0, 30.0], "hum": [0.4, 0.6, 0.8]})
target = pd.Series([100.0, 250.0, 300.0])
asset = DatasetAsset(
    features, target, problem="regression", target_name="rentals", dataset_name="mine"
)

print(asset.name(), asset.problem_type(), asset.columns(), asset.target_column())
print(asset.full_dataframe())
