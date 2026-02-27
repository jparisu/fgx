from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing.RegressionBaseConfiguration import RegressionBaseConfiguration
from fgx.coring.configuring.featuring.CategoricalFeatureConfiguration import CategoricalFeatureConfiguration
from fgx.coring.configuring.featuring.ContinuousFeatureConfiguration import ContinuousFeatureConfiguration
from fgx.resourcing.modeling.DummyRegressionModel import DummyRegressionModel


def test_continuous_feature_configuration_methods() -> None:
    feature = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.array([0.0, 1.0, 2.0]))
    assert feature.check()
    assert feature.is_numeric()
    np.testing.assert_allclose(feature.intermediate_feature_values(), np.array([0.5, 1.5]))


def test_categorical_feature_configuration_methods() -> None:
    feature = CategoricalFeatureConfiguration(study_feature="kind", feature_values=np.array(["a", "b"]))
    assert feature.check()
    assert feature.is_categorical()


def test_feature_configuration_from_default() -> None:
    df_x = pd.DataFrame({"x": [0.0, 1.0], "kind": ["a", "b"]})
    model = DummyRegressionModel(lambda x: x["x"].to_numpy())
    base = RegressionBaseConfiguration(model=model, df_X=df_x)

    continuous = ContinuousFeatureConfiguration.from_default(base=base, study_feature="x", bins=3)
    categorical = CategoricalFeatureConfiguration.from_default(base=base, study_feature="kind")

    assert continuous.check()
    assert categorical.check()
    assert categorical.categories is not None
    np.testing.assert_array_equal(categorical.categories, np.array(["a", "b"]))
