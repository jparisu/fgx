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


def test_marginal_diagonal_weights_are_binary() -> None:
    # The complement feature is held at each instance's own value in the virtual
    # grid, so it always matches; the marginal weight must be pure studied-feature
    # bin membership (0 or 1), never diluted to 0.5 by averaging dimensions.
    dataset = pd.DataFrame({"x": np.linspace(0.0, 10.0, 12), "y": np.linspace(0.0, 5.0, 12)})
    configuration = ConfigurationContext(
        base_configuration=RegressionBaseConfiguration(
            model=lambda X: X["x"].to_numpy(dtype=float),
            dataset=dataset,
        ),
        feature_configurations=[NumericalFeatureConfiguration("x", np.linspace(0.0, 10.0, 20))],
    )
    weights = LocalityContext(configuration).diagonal_weights("marginal")
    values = np.asarray(weights._values, dtype=float)
    assert set(np.unique(values).tolist()) <= {0.0, 1.0}
    assert values.min() == 0.0 and values.max() == 1.0


def test_weights_shape_matches_virtual_grid_shape() -> None:
    configuration_context = _configuration_context()
    locality_context = LocalityContext(configuration_context)

    weights = locality_context.weights("uniform", np.array([0.0, 1.0]))

    assert weights.shape() == configuration_context.get_grid().shape()


def test_diagonal_weights_matches_weights_diagonal() -> None:
    configuration_context = _configuration_context()
    locality_context = LocalityContext(configuration_context)
    grid = configuration_context.get_grid()
    base = configuration_context.base_configuration.dataset.to_numpy()

    for name in ("uniform", "marginal", "kernel"):
        expected = np.empty(grid.shape(), dtype=float)
        for index, point in enumerate(base):
            per_row = locality_context.weights(name, np.asarray(point).reshape(-1))
            expected[..., index] = per_row._values[..., index]

        diagonal = locality_context.diagonal_weights(name, grid)

        assert diagonal.shape() == grid.shape()
        np.testing.assert_array_equal(diagonal._values, expected)


def test_diagonal_weights_binds_to_provided_grid() -> None:
    configuration_context = _configuration_context()
    locality_context = LocalityContext(configuration_context)
    grid = configuration_context.get_grid()

    result = locality_context.diagonal_weights("uniform", grid)

    assert result.grid() is grid


def test_custom_locality_can_be_registered_and_used() -> None:
    configuration_context = _configuration_context()
    locality_context = LocalityContext(configuration_context)
    locality_context.register("constant", ConstantLocality(0.25))

    weights = locality_context.weights("constant", np.array([0.0, 1.0]))

    assert weights.shape() == configuration_context.get_grid().shape()
    assert weights[0, 0] == 0.25
