"""A classifier and its reference data; the model returns one probability per class."""

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing import ClassificationBaseConfiguration

data = pd.DataFrame({"x": [-1.0, 0.0, 2.0]})


def model(frame: pd.DataFrame):
    """The model: the probability of each class, from a logistic curve."""
    p = 1 / (1 + np.exp(-frame["x"].to_numpy()))
    return np.column_stack([1 - p, p])  # one column per class


base = ClassificationBaseConfiguration(model, data, class_names=["no", "yes"])
print(base.classes())
print({name: values.round(3) for name, values in base.predict(data).items()})
