from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing.ClassificationBaseConfiguration import ClassificationBaseConfiguration
from fgx.coring.configuring.basing.RegressionBaseConfiguration import RegressionBaseConfiguration
from fgx.resourcing.modeling.DummyClassificationModel import DummyClassificationModel
from fgx.resourcing.modeling.DummyRegressionModel import DummyRegressionModel


def test_regression_base_configuration_predict_and_check() -> None:
    df_x = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    model = DummyRegressionModel(lambda x: x["x"].to_numpy() * 2.0)

    configuration = RegressionBaseConfiguration(model=model, df_X=df_x)
    assert configuration.check()

    predictions = configuration.predict(df_x)
    assert len(predictions) == 1
    np.testing.assert_allclose(predictions[0], np.array([2.0, 4.0, 6.0]))


def test_classification_base_configuration_predict_and_classes() -> None:
    df_x = pd.DataFrame({"x": [1.0, 2.0]})
    model = DummyClassificationModel(
        model_prediction_proba=lambda x: np.tile(np.array([[0.2, 0.8]]), (len(x), 1)),
        classes=["neg", "pos"],
    )

    configuration = ClassificationBaseConfiguration(model=model, df_X=df_x)
    assert configuration.check()
    assert configuration.classes() == ["neg", "pos"]

    predictions = configuration.predict(df_x)
    assert len(predictions) == 2
    np.testing.assert_allclose(predictions[0], np.array([0.2, 0.2]))
    np.testing.assert_allclose(predictions[1], np.array([0.8, 0.8]))

    by_class = configuration.predict_by_class(df_x)
    np.testing.assert_allclose(by_class["neg"], np.array([0.2, 0.2]))
    np.testing.assert_allclose(by_class["pos"], np.array([0.8, 0.8]))
