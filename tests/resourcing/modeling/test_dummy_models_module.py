import numpy as np
import pandas as pd
import pytest

from fgx.resourcing.modeling import DummyClassificationModel, DummyRegressionModel


def test_dummy_model_predict() -> None:
    model = DummyRegressionModel(lambda x: x["a"].to_numpy() * 2.0)
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    y_pred = model.predict(x)

    assert np.allclose(y_pred, np.array([2.0, 4.0, 6.0]))


def test_dummy_model_predict_rejects_wrong_shape() -> None:
    model = DummyRegressionModel(lambda x: np.array([1.0]))
    x = pd.DataFrame({"a": [1.0, 2.0]})

    with pytest.raises(ValueError, match="one value per input row"):
        model.predict(x)


def test_dummy_classification_model_predict_and_proba() -> None:
    model = DummyClassificationModel(
        model_prediction_proba=lambda x: np.tile(np.array([[0.2, 0.8]]), (len(x), 1)),
        classes=("neg", "pos"),
    )
    x = pd.DataFrame({"a": [1.0, 2.0]})

    proba = model.predict_proba(x)
    pred = model.predict(x)

    assert proba.shape == (2, 2)
    assert pred.tolist() == ["pos", "pos"]


def test_dummy_classification_model_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        DummyClassificationModel(lambda x: np.zeros((len(x), 0)), classes=())

    model = DummyClassificationModel(lambda x: np.array([0.1, 0.9]), classes=(0, 1))
    with pytest.raises(ValueError, match="2D array"):
        model.predict_proba(pd.DataFrame({"a": [1.0]}))

    model_rows = DummyClassificationModel(lambda x: np.array([[0.1, 0.9]]), classes=(0, 1))
    with pytest.raises(ValueError, match="one row per input sample"):
        model_rows.predict_proba(pd.DataFrame({"a": [1.0, 2.0]}))

    model_cols = DummyClassificationModel(lambda x: np.array([[0.1, 0.6, 0.3]]), classes=(0, 1))
    with pytest.raises(ValueError, match="must match number of classes"):
        model_cols.predict_proba(pd.DataFrame({"a": [1.0]}))
