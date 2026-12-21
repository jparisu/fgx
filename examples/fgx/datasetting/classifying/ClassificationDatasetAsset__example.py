"""Any table with a class column becomes a classification dataset."""

import pandas as pd

from fgx.datasetting.classifying import ClassificationDatasetAsset

frame = pd.DataFrame({"x": [0.1, 0.4, 0.8, 0.9], "label": ["no", "no", "yes", "yes"]})
asset = ClassificationDatasetAsset.from_dataframe(frame, "label", dataset_name="mine")
print(asset.problem_type(), asset.columns(), asset.class_names())
