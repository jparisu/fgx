from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.basing.ClassificationBaseConfiguration import ClassificationBaseConfiguration
from fgx.coring.configuring.basing.RegressionBaseConfiguration import RegressionBaseConfiguration
from fgx.resourcing.modeling.DummyClassificationModel import DummyClassificationModel
from fgx.resourcing.modeling.DummyRegressionModel import DummyRegressionModel


class _NoPredictModel:
    pass


def test_base_configuration_common_helpers() -> None:
    df_x = pd.DataFrame({"x": [1.0, 2.0]})
    cfg = RegressionBaseConfiguration(model=DummyRegressionModel(lambda x: x["x"].to_numpy()), df_X=df_x)

    assert cfg.features() == ["x"]
    real = cfg.get_real_predictions()
    assert len(real) == 1
    np.testing.assert_allclose(real[0], np.array([1.0, 2.0]))


def test_regression_base_configuration_error_paths() -> None:
    df_x = pd.DataFrame({"x": [1.0, 2.0]})
    bad_cfg = RegressionBaseConfiguration(model=_NoPredictModel(), df_X=df_x)

    assert not bad_cfg.check(throw=False)
    with pytest.raises(ValueError, match="predict"):
        bad_cfg.check()


def test_classification_base_configuration_additional_methods() -> None:
    df_x = pd.DataFrame({"x": [1.0, 2.0]})
    model = DummyClassificationModel(
        model_prediction_proba=lambda x: np.tile(np.array([[0.4, 0.6]]), (len(x), 1)),
        classes=["neg", "pos"],
    )
    cfg = ClassificationBaseConfiguration(model=model, df_X=df_x)

    by_class_1 = cfg.get_real_predictions_by_class()
    by_class_2 = cfg.get_real_predictions_by_class()
    assert by_class_1 is by_class_2
    np.testing.assert_allclose(by_class_1["neg"], np.array([0.4, 0.4]))


def test_classification_base_configuration_check_class_mismatch() -> None:
    df_x = pd.DataFrame({"x": [1.0, 2.0]})
    model = DummyClassificationModel(
        model_prediction_proba=lambda x: np.tile(np.array([[0.4, 0.6]]), (len(x), 1)),
        classes=["neg", "pos"],
    )
    cfg = ClassificationBaseConfiguration(model=model, df_X=df_x, classes=["a", "b", "c"])

    assert not cfg.check(throw=False)
    with pytest.raises(ValueError, match="Provided classes"):
        cfg.check()
