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


def test_predictions_share_the_configuration_grid() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0]})
    configuration_context = ConfigurationContext(
        base_configuration=RegressionBaseConfiguration(
            model=lambda X: X["x"].to_numpy(float), dataset=dataset
        ),
        feature_configurations=[NumericalFeatureConfiguration("x", np.array([0.0, 1.0]))],
    )

    predictions = PredictionContext(configuration_context).predictions()

    assert predictions.grid() is configuration_context.get_grid()
    assert predictions[1, 0] == {"target": 1.0}


def test_predictions_without_studied_features_edge_case() -> None:
    dataset = pd.DataFrame({"x": [2.0, 3.0]})
    configuration_context = ConfigurationContext(
        RegressionBaseConfiguration(model=lambda X: X["x"].to_numpy(float), dataset=dataset)
    )

    predictions = PredictionContext(configuration_context).predictions()

    assert predictions.shape() == (2,)
    assert predictions[1] == {"target": 3.0}


def test_predictions_propagate_model_shape_errors() -> None:
    import pytest

    dataset = pd.DataFrame({"x": [0.0, 1.0]})
    configuration_context = ConfigurationContext(
        RegressionBaseConfiguration(model=lambda X: np.zeros((len(X), 2)), dataset=dataset),
        [NumericalFeatureConfiguration("x", np.array([0.0]))],
    )

    with pytest.raises(ValueError, match="columns"):
        PredictionContext(configuration_context).predictions()
