"""The model's predictions over the whole virtual dataset, computed once and kept."""

import pandas as pd

from fgx.coring import PredictionContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration

calls = []


def model(frame: pd.DataFrame):
    """The model: the square of x, counting the rows it receives."""
    calls.append(len(frame))  # count the calls to the model
    return frame["x"].to_numpy() ** 2


base = RegressionBaseConfiguration(model, pd.DataFrame({"x": [1.0, 2.0, 3.0]}))
predictions = PredictionContext(ConfigurationContext(base))
first = predictions.predictions()
again = predictions.predictions()
print(first is again, first.shape(), "rows sent to the model per call:", calls)
