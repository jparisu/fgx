from __future__ import annotations

import numpy as np

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.locality.LocalityContext import LocalityContext


def test_locality_context_default_names_aliases_and_cache(numeric_core_configuration: CoreConfiguration) -> None:
    context = LocalityContext(numeric_core_configuration)
    names = set(context.localities())

    assert "__uniform__" in names
    assert "__marginal__" in names
    assert "__kernel__" in names
    assert "uniform" in names
    assert "marginal" in names
    assert "kernel" in names

    assert context.get_locality("uniform") is context.get_locality("__uniform__")

    weights_alias = context.get_locality_weights("uniform")
    weights_reserved = context.get_locality_weights("__uniform__")

    assert weights_alias is weights_reserved
    for target in weights_alias.targets:
        np.testing.assert_allclose(target, np.ones_like(target, dtype=float))
