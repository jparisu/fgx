from __future__ import annotations

from abc import ABC

import numpy as np

from fgx.coring.configuring.featuring import FeatureConfiguration


class ConcreteFeatureConfiguration(FeatureConfiguration):
    @classmethod
    def from_default(cls, *args: object, **kwargs: object) -> ConcreteFeatureConfiguration:
        return cls(study_feature="feature", feature_values=np.array([1.0, 2.0]))


def test_feature_configuration_is_abstract_base_class() -> None:
    assert issubclass(FeatureConfiguration, ABC)


def test_constructor_stores_study_feature_and_values() -> None:
    configuration = ConcreteFeatureConfiguration(
        study_feature="income",
        feature_values=np.array([10.0, 20.0, 30.0]),
    )

    assert configuration.study_feature == "income"
    np.testing.assert_array_equal(configuration.feature_values, np.array([10.0, 20.0, 30.0]))
