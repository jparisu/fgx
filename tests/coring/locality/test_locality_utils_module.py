from __future__ import annotations

import numpy as np

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.locality.locality_utils import (
    default_localities,
    default_locality_aliases,
    generate_kernel_locality,
    generate_marginal_locality,
    generate_uniform_locality,
    is_default_locality_name,
    reckon_locality_weights,
)
from fgx.mathing.localiting.locality import UniformLocality


def test_locality_utils_default_builders(numeric_core_configuration: CoreConfiguration) -> None:
    uniform = generate_uniform_locality(numeric_core_configuration)
    marginal = generate_marginal_locality(numeric_core_configuration)
    kernel = generate_kernel_locality(numeric_core_configuration)

    assert uniform(np.array([0.0]), np.array([1.0])) == 1.0
    assert 0.0 <= marginal(np.array([0.0]), np.array([0.5])) <= 1.0
    assert 0.0 <= kernel(np.array([0.0]), np.array([0.5])) <= 1.0

    defaults = default_localities(numeric_core_configuration)
    assert set(defaults.keys()) == {"__uniform__", "__marginal__", "__kernel__"}

    aliases = default_locality_aliases()
    assert aliases["uniform"] == "__uniform__"
    assert is_default_locality_name("__uniform__")
    assert not is_default_locality_name("uniform")


def test_reckon_locality_weights_shape(numeric_core_configuration: CoreConfiguration) -> None:
    weights = reckon_locality_weights(numeric_core_configuration, UniformLocality())
    assert weights.n_planes() == 2
    for target in weights.targets:
        assert target.shape == (3,)
        np.testing.assert_allclose(target, np.ones_like(target, dtype=float))
