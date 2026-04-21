from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.LocalityContext import LocalityContext
from fgx.mathing.localiting import Locality


class ConstantLocality(Locality):
    def __init__(self, value: float) -> None:
        self._value = value

    def locality(self, point1: np.ndarray, point2: np.ndarray) -> float:
        return self._value

    def max_locality(self) -> float:
        return self._value

    def min_locality(self) -> float:
        return self._value


def _configuration_context() -> ConfigurationContext:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 5.0]})
    return ConfigurationContext(
        base_configuration=RegressionBaseConfiguration(
            model=lambda X: X["x"].to_numpy(dtype=float) + X["y"].to_numpy(dtype=float),
            dataset=dataset,
        ),
        feature_configurations=[
            NumericalFeatureConfiguration("x", np.array([0.0, 1.0])),
        ],
    )


def test_builtin_localities_are_registered_on_construction() -> None:
    locality_context = LocalityContext(_configuration_context())

    assert locality_context.registry.contains("marginal")
    assert locality_context.registry.contains("kernel")
    assert locality_context.registry.contains("uniform")


def test_weights_shape_matches_virtual_grid_shape() -> None:
    configuration_context = _configuration_context()
    locality_context = LocalityContext(configuration_context)

    weights = locality_context.weights("uniform", np.array([0.0, 1.0]))

    assert weights.shape() == configuration_context.get_grid().shape()


def test_custom_locality_can_be_registered_and_used() -> None:
    configuration_context = _configuration_context()
    locality_context = LocalityContext(configuration_context)
    locality_context.register("constant", ConstantLocality(0.25))

    weights = locality_context.weights("constant", np.array([0.0, 1.0]))

    assert weights.shape() == configuration_context.get_grid().shape()
    assert weights[0, 0] == 0.25
