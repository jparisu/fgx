from __future__ import annotations

import pytest

from fgx.visualizing.coloring import ColorRegistry


@pytest.fixture(autouse=True)
def _reset_registry() -> None:
    ColorRegistry.reset_instance()


# ---------------------------------------------------------------------------
# register and get
# ---------------------------------------------------------------------------


def test_register_and_retrieve_custom_color() -> None:
    ColorRegistry().register("mypink", (1.0, 0.75, 0.8, 1.0))
    result = ColorRegistry().get("mypink")
    assert result == pytest.approx((1.0, 0.75, 0.8, 1.0), abs=1e-6)


def test_register_multiple_colors_all_retrievable() -> None:
    ColorRegistry().register("c1", (0.1, 0.2, 0.3, 1.0))
    ColorRegistry().register("c2", (0.4, 0.5, 0.6, 1.0))
    assert ColorRegistry().get("c1") == pytest.approx((0.1, 0.2, 0.3, 1.0))
    assert ColorRegistry().get("c2") == pytest.approx((0.4, 0.5, 0.6, 1.0))


def test_get_unknown_key_raises_key_error() -> None:
    with pytest.raises(KeyError):
        ColorRegistry().get("unknown_color_xyz")


def test_register_duplicate_key_raises_key_error() -> None:
    ColorRegistry().register("dup", (0.1, 0.1, 0.1, 1.0))
    with pytest.raises(KeyError):
        ColorRegistry().register("dup", (0.2, 0.2, 0.2, 1.0))


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------


def test_reset_clears_registered_colors() -> None:
    ColorRegistry().register("temp", (0.5, 0.5, 0.5, 1.0))
    ColorRegistry.reset_instance()
    with pytest.raises(KeyError):
        ColorRegistry().get("temp")


def test_reset_allows_reregistering_same_key() -> None:
    ColorRegistry().register("key", (0.1, 0.1, 0.1, 1.0))
    ColorRegistry.reset_instance()
    ColorRegistry().register("key", (0.9, 0.9, 0.9, 1.0))
    assert ColorRegistry().get("key") == pytest.approx((0.9, 0.9, 0.9, 1.0))


# ---------------------------------------------------------------------------
# singleton identity
# ---------------------------------------------------------------------------


def test_singleton_returns_same_registry_instance() -> None:
    r1 = ColorRegistry()
    r2 = ColorRegistry()
    assert r1 is r2


def test_singleton_shares_state_across_calls() -> None:
    ColorRegistry().register("shared", (0.3, 0.3, 0.3, 1.0))
    assert ColorRegistry().get("shared") == pytest.approx((0.3, 0.3, 0.3, 1.0))
