from __future__ import annotations

import pytest

from fgx.visualizing import Color, ColorRegistry


@pytest.fixture(autouse=True)
def _reset_registry() -> None:
    ColorRegistry.reset()


def test_visualizing_exports_coloring_public_api() -> None:
    assert Color.__name__ == "Color"
    assert ColorRegistry.__class__.__name__ == "GenericSingleton"


def test_coloring_workflow_prefers_registered_names_and_falls_back_to_matplotlib() -> None:
    ColorRegistry().register("brand", (0.2, 0.3, 0.4, 0.9))

    custom = Color.from_name("brand")
    builtin = Color.from_name("red")

    assert custom.to_rgba() == pytest.approx((0.2, 0.3, 0.4, 0.9), abs=1e-6)
    assert builtin.to_rgba() == pytest.approx((1.0, 0.0, 0.0, 1.0), abs=1e-3)
