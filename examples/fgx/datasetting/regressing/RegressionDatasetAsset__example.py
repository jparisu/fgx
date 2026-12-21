"""Any table with a numeric column to predict becomes a regression dataset."""

import pandas as pd

from fgx.datasetting.regressing import RegressionDatasetAsset

frame = pd.DataFrame({"temp": [10.0, 20.0, 30.0], "rentals": [100.0, 250.0, 300.0]})
asset = RegressionDatasetAsset.from_dataframe(frame, "rentals", dataset_name="mine")
print(asset.problem_type(), asset.columns(), asset.target_column())
