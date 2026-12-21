"""A known function used as the model: explain the truth, with nothing to fit."""

import numpy as np
import pandas as pd

from fgx.datasetting.modeling import ClosedFormModelBuilder

X = pd.DataFrame({"x1": [0.0, 1.0, 2.0], "x2": [1.0, 1.0, 1.0]})
truth = ClosedFormModelBuilder(
    lambda frame: np.sin(frame["x1"].to_numpy()) + frame["x2"].to_numpy()
)
predict = truth.fit(X, np.zeros(3), problem_type="regression").prediction_callable()
print(predict(X).round(3))
