from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.basing.ClassificationBaseConfiguration import ClassificationBaseConfiguration
from fgx.coring.configuring.basing.RegressionBaseConfiguration import RegressionBaseConfiguration
from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.configuring.featuring.CategoricalFeatureConfiguration import CategoricalFeatureConfiguration
from fgx.coring.configuring.featuring.ContinuousFeatureConfiguration import ContinuousFeatureConfiguration
from fgx.resourcing.modeling.DummyClassificationModel import DummyClassificationModel
from fgx.resourcing.modeling.DummyRegressionModel import DummyRegressionModel


@pytest.fixture
def numeric_core_configuration() -> CoreConfiguration:
    df_x = pd.DataFrame(
        {
            "x": np.array([0.0, 1.0]),
            "z": np.array([10.0, 20.0]),
        }
    )

    model = DummyRegressionModel(lambda x: 2.0 * x["x"].to_numpy() + x["z"].to_numpy())
    base = RegressionBaseConfiguration(model=model, df_X=df_x)
    feature = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.array([0.0, 1.0, 2.0]))

    configuration = CoreConfiguration(base=base, study_features=[feature])
    assert configuration.check()
    return configuration


@pytest.fixture
def classification_core_configuration() -> CoreConfiguration:
    df_x = pd.DataFrame(
        {
            "x": np.array([0.0, 1.0]),
            "z": np.array([10.0, 20.0]),
        }
    )

    model = DummyClassificationModel(
        model_prediction_proba=lambda x: np.column_stack(
            [
                np.clip(1.0 - 0.1 * x["x"].to_numpy(), 0.0, 1.0),
                np.clip(0.1 * x["x"].to_numpy(), 0.0, 1.0),
            ]
        ),
        classes=["neg", "pos"],
    )
    base = ClassificationBaseConfiguration(model=model, df_X=df_x)
    feature = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.array([0.0, 1.0, 2.0]))

    configuration = CoreConfiguration(base=base, study_features=[feature])
    assert configuration.check()
    return configuration


@pytest.fixture
def categorical_core_configuration() -> CoreConfiguration:
    df_x = pd.DataFrame(
        {
            "cat": np.array(["a", "b"]),
            "z": np.array([10.0, 20.0]),
        }
    )

    model = DummyRegressionModel(lambda x: x["z"].to_numpy())
    base = RegressionBaseConfiguration(model=model, df_X=df_x)
    feature = CategoricalFeatureConfiguration(study_feature="cat", feature_values=np.array(["a", "b"]))

    configuration = CoreConfiguration(base=base, study_features=[feature])
    assert configuration.check()
    return configuration
