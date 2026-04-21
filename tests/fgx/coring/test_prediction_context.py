from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.PredictionContext import PredictionContext


def test_predictions_are_cached_after_first_access() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "y": [1.0, 2.0]})
    call_count = 0

    def model(X: pd.DataFrame) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return X["x"].to_numpy(dtype=float) + X["y"].to_numpy(dtype=float)

    configuration_context = ConfigurationContext(
        base_configuration=RegressionBaseConfiguration(model=model, dataset=dataset),
        feature_configurations=[
            NumericalFeatureConfiguration("x", np.array([0.0, 1.0])),
        ],
    )
    prediction_context = PredictionContext(configuration_context)

    first = prediction_context.predictions()
    second = prediction_context.predictions()

    assert first is second
    assert call_count == 1
