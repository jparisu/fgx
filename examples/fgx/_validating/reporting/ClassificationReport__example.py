"""The result of a classification validation: does the explanation pick the model's class?"""

import numpy as np
import pandas as pd

from fgx._validating import ValidationConfiguration, ValidationRunner
from fgx.coring.configuring.basing import ClassificationBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import UniformLocality


def model(frame: pd.DataFrame):
    """The model: the probability of each class, from a logistic curve."""
    p = 1 / (1 + np.exp(-3 * (frame["x"] + 0.4 * frame["z"]).to_numpy()))
    return np.column_stack([1 - p, p])


data = pd.DataFrame({"x": np.linspace(-2.0, 2.0, 12), "z": [1.0, -1.0] * 6})
base = ClassificationBaseConfiguration(model, data, class_names=["no", "yes"])
x = NumericalFeatureConfiguration("x", np.linspace(-2.0, 2.0, 12))
configuration = ValidationConfiguration(base, UniformLocality(), [x], k=-1, statistic="mean")
(report,) = ValidationRunner().run(configuration)

print("accuracy", round(report.accuracy(), 3))
print(
    "yes: precision", round(report.precision("yes"), 3), " recall", round(report.recall("yes"), 3)
)
print(report.confusion_matrix())  # rows: the model's class, columns: the explanation's
