from __future__ import annotations

import pytest

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.locality.LocalityContext import LocalityContext, LocalityRegistry
from fgx.mathing.localiting.locality import UniformLocality


def test_locality_context_additional_methods(numeric_core_configuration: CoreConfiguration) -> None:
    context = LocalityContext(numeric_core_configuration, register_default_localities=False)
    assert context.localities() == []
    assert context.get_configuration() is numeric_core_configuration

    locality = UniformLocality()
    context.register_locality(locality=locality, name="  MyLoc  ", aliases=["m"])
    assert context.get_locality("myloc") is locality
    assert context.get_locality("m") is locality

    context.register_alias(alias="my_alias", target="m")
    assert context.get_locality("my_alias") is locality

    weights_by_name = context.get_locality_weights("my_alias")
    weights_by_obj = context.get_locality_weights_for(locality)
    assert weights_by_name is weights_by_obj
    weights_direct = context._get_locality_weights(locality)
    assert weights_direct is weights_by_name

    assert LocalityRegistry._locality_naming_convention("  A_B  ") == "a_b"
    context._clear_caches()


def test_locality_context_missing_name_error(numeric_core_configuration: CoreConfiguration) -> None:
    context = LocalityContext(numeric_core_configuration, register_default_localities=False)
    with pytest.raises(KeyError, match="not found"):
        context.get_locality("missing")
