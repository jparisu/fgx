from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.basing.RegressionBaseConfiguration import RegressionBaseConfiguration
from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.configuring.featuring.ContinuousFeatureConfiguration import ContinuousFeatureConfiguration
from fgx.resourcing.modeling.DummyRegressionModel import DummyRegressionModel


def test_core_configuration_metadata_helpers(
    numeric_core_configuration: CoreConfiguration,
    categorical_core_configuration: CoreConfiguration,
) -> None:
    cfg = numeric_core_configuration
    assert cfg.features_to_study() == ["x"]
    assert cfg.features_to_study_length() == 1
    assert cfg.non_study_features() == ["z"]
    assert list(cfg.study_feature_dataframe().columns) == ["x"]
    assert not cfg.has_categorical_features()

    assert categorical_core_configuration.has_categorical_features()


def test_core_configuration_check_validation_paths() -> None:
    df_x = pd.DataFrame({"x": [0.0, 1.0], "z": [2.0, 3.0]})
    base = RegressionBaseConfiguration(model=DummyRegressionModel(lambda x: x["x"].to_numpy()), df_X=df_x)

    f1 = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.array([0.0, 1.0]))
    f_dup = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.array([0.0, 1.0]))
    dup_cfg = CoreConfiguration(base=base, study_features=[f1, f_dup])
    assert not dup_cfg.check(throw=False)
    with pytest.raises(ValueError, match="unique"):
        dup_cfg.check(throw=True)

    f_missing = ContinuousFeatureConfiguration(study_feature="missing", feature_values=np.array([0.0, 1.0]))
    missing_cfg = CoreConfiguration(base=base, study_features=[f_missing])
    assert not missing_cfg.check(throw=False)
    with pytest.raises(ValueError, match="not present"):
        missing_cfg.check(throw=True)


def test_core_configuration_predict_with_modifications_validation(
    numeric_core_configuration: CoreConfiguration,
) -> None:
    with pytest.raises(ValueError, match="Point dimension"):
        numeric_core_configuration.predict_with_modifications(point=np.array([1.0, 2.0]))
