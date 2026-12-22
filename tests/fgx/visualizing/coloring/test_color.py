from __future__ import annotations

import pytest

from fgx.visualizing.coloring import Color, ColorRegistry


@pytest.fixture(autouse=True)
def _reset_registry() -> None:
    ColorRegistry.reset_instance()


# ---------------------------------------------------------------------------
# from_name
# ---------------------------------------------------------------------------


def test_from_name_red_returns_correct_rgba() -> None:
    c = Color.from_name("red")
    assert c.to_rgba() == pytest.approx((1.0, 0.0, 0.0, 1.0), abs=1e-3)


def test_from_name_blue_returns_correct_rgba() -> None:
    c = Color.from_name("blue")
    r, g, b, a = c.to_rgba()
    assert b == pytest.approx(1.0, abs=1e-3)
    assert a == pytest.approx(1.0, abs=1e-3)


def test_from_name_custom_registered_takes_priority() -> None:
    custom = (0.1, 0.2, 0.3, 1.0)
    ColorRegistry().register("mycolor", custom)
    c = Color.from_name("mycolor")
    assert c.to_rgba() == pytest.approx(custom, abs=1e-6)


def test_from_name_invalid_raises_value_error() -> None:
    with pytest.raises((ValueError, KeyError)):
        Color.from_name("not_a_real_color_xyz")


# ---------------------------------------------------------------------------
# from_hex
# ---------------------------------------------------------------------------


def test_from_hex_six_digit_pure_red() -> None:
    c = Color.from_hex("#ff0000")
    assert c.to_rgba() == pytest.approx((1.0, 0.0, 0.0, 1.0), abs=1e-3)


def test_from_hex_eight_digit_with_alpha() -> None:
    c = Color.from_hex("#ff000080")
    r, g, b, a = c.to_rgba()
    assert r == pytest.approx(1.0, abs=1e-3)
    assert a == pytest.approx(128 / 255.0, abs=1e-3)


def test_from_hex_black() -> None:
    c = Color.from_hex("#000000")
    assert c.to_rgba() == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-3)


def test_from_hex_invalid_length_raises_value_error() -> None:
    with pytest.raises(ValueError):
        Color.from_hex("#abc")


# ---------------------------------------------------------------------------
# from_rgb
# ---------------------------------------------------------------------------


def test_from_rgb_pure_red() -> None:
    c = Color.from_rgb((255, 0, 0))
    assert c.to_rgba() == pytest.approx((1.0, 0.0, 0.0, 1.0), abs=1e-3)


def test_from_rgb_mid_values() -> None:
    c = Color.from_rgb((0, 128, 255))
    r, g, b, a = c.to_rgba()
    assert r == pytest.approx(0.0, abs=1e-3)
    assert g == pytest.approx(128 / 255.0, abs=1e-3)
    assert b == pytest.approx(1.0, abs=1e-3)
    assert a == pytest.approx(1.0, abs=1e-3)


def test_from_rgb_black_is_all_zeros() -> None:
    c = Color.from_rgb((0, 0, 0))
    r, g, b, a = c.to_rgba()
    assert r == pytest.approx(0.0)
    assert g == pytest.approx(0.0)
    assert b == pytest.approx(0.0)
    assert a == pytest.approx(1.0)


def test_from_rgb_alpha_is_always_one() -> None:
    c = Color.from_rgb((100, 150, 200))
    assert c.to_rgba()[3] == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# from_rgba
# ---------------------------------------------------------------------------


def test_from_rgba_full_opacity_red() -> None:
    c = Color.from_rgba((255, 0, 0, 255))
    assert c.to_rgba() == pytest.approx((1.0, 0.0, 0.0, 1.0), abs=1e-3)


def test_from_rgba_half_opacity() -> None:
    c = Color.from_rgba((255, 0, 0, 128))
    r, _, _, a = c.to_rgba()
    assert r == pytest.approx(1.0, abs=1e-3)
    assert a == pytest.approx(128 / 255.0, abs=1e-3)


def test_from_rgba_fully_transparent_black() -> None:
    c = Color.from_rgba((0, 0, 0, 0))
    assert c.to_rgba() == pytest.approx((0.0, 0.0, 0.0, 0.0), abs=1e-3)


def test_from_rgba_white_full_opacity() -> None:
    c = Color.from_rgba((255, 255, 255, 255))
    assert c.to_rgba() == pytest.approx((1.0, 1.0, 1.0, 1.0), abs=1e-3)


# ---------------------------------------------------------------------------
# from_palette
# ---------------------------------------------------------------------------


def test_from_palette_continuous_start() -> None:
    c = Color.from_palette("viridis", 0.0)
    assert len(c.to_rgba()) == 4


def test_from_palette_continuous_mid() -> None:
    c = Color.from_palette("viridis", 0.5)
    assert len(c.to_rgba()) == 4


def test_from_palette_discrete_index_zero_matches_start() -> None:
    c_continuous = Color.from_palette("viridis", 0.0)
    c_discrete = Color.from_palette("viridis", 0, 5)
    assert c_continuous.to_rgba() == pytest.approx(c_discrete.to_rgba(), abs=1e-6)


def test_from_palette_discrete_last_index_matches_end() -> None:
    c_continuous = Color.from_palette("viridis", 1.0)
    c_discrete = Color.from_palette("viridis", 4, 5)
    assert c_continuous.to_rgba() == pytest.approx(c_discrete.to_rgba(), abs=1e-6)


def test_from_palette_out_of_range_clamps_silently() -> None:
    c_low = Color.from_palette("viridis", -0.5)
    c_start = Color.from_palette("viridis", 0.0)
    assert c_low.to_rgba() == pytest.approx(c_start.to_rgba(), abs=1e-6)


def test_from_palette_invalid_name_raises() -> None:
    with pytest.raises((KeyError, ValueError)):
        Color.from_palette("not_a_real_palette_xyz", 0.5)


# ---------------------------------------------------------------------------
# to_rgba
# ---------------------------------------------------------------------------


def test_to_rgba_returns_stored_tuple() -> None:
    rgba = (0.2, 0.4, 0.6, 0.8)
    c = Color(rgba)
    assert c.to_rgba() == rgba


def test_to_rgba_is_four_floats() -> None:
    c = Color.from_name("red")
    result = c.to_rgba()
    assert len(result) == 4
    assert all(isinstance(v, float) for v in result)


def test_to_rgba_channels_in_unit_range() -> None:
    c = Color.from_name("green")
    assert all(0.0 <= v <= 1.0 for v in c.to_rgba())


# ---------------------------------------------------------------------------
# to_hex
# ---------------------------------------------------------------------------


def test_to_hex_pure_red() -> None:
    c = Color((1.0, 0.0, 0.0, 1.0))
    assert c.to_hex() == "#ff0000ff"


def test_to_hex_black_full_opacity() -> None:
    c = Color((0.0, 0.0, 0.0, 1.0))
    assert c.to_hex() == "#000000ff"


def test_to_hex_starts_with_hash() -> None:
    c = Color.from_name("blue")
    assert c.to_hex().startswith("#")


def test_to_hex_has_correct_length() -> None:
    c = Color.from_name("blue")
    assert len(c.to_hex()) == 9


# ---------------------------------------------------------------------------
# to_rgb
# ---------------------------------------------------------------------------


def test_to_rgb_pure_red() -> None:
    c = Color((1.0, 0.0, 0.0, 1.0))
    assert c.to_rgb() == (255, 0, 0)


def test_to_rgb_mid_value() -> None:
    c = Color((0.0, 0.5, 0.0, 1.0))
    _, g, _ = c.to_rgb()
    assert g == round(0.5 * 255)


def test_to_rgb_discards_alpha() -> None:
    c = Color((1.0, 0.0, 0.0, 0.5))
    assert len(c.to_rgb()) == 3


def test_to_rgb_returns_integers() -> None:
    c = Color.from_name("red")
    assert all(isinstance(v, int) for v in c.to_rgb())


# ---------------------------------------------------------------------------
# to_rgba255
# ---------------------------------------------------------------------------


def test_to_rgba255_pure_red() -> None:
    c = Color((1.0, 0.0, 0.0, 1.0))
    assert c.to_rgba255() == (255, 0, 0, 255)


def test_to_rgba255_half_alpha() -> None:
    c = Color((1.0, 0.0, 0.0, 0.5))
    _, _, _, a = c.to_rgba255()
    assert a == round(0.5 * 255)


def test_to_rgba255_returns_four_integers() -> None:
    c = Color.from_name("blue")
    result = c.to_rgba255()
    assert len(result) == 4
    assert all(isinstance(v, int) for v in result)


def test_to_rgba255_values_in_0_255() -> None:
    c = Color.from_name("green")
    assert all(0 <= v <= 255 for v in c.to_rgba255())


# ---------------------------------------------------------------------------
# blend
# ---------------------------------------------------------------------------


def test_blend_alpha_zero_returns_self() -> None:
    red = Color((1.0, 0.0, 0.0, 1.0))
    blue = Color((0.0, 0.0, 1.0, 1.0))
    result = red.blend(blue, 0.0)
    assert result.to_rgba() == pytest.approx(red.to_rgba(), abs=1e-6)


def test_blend_alpha_one_returns_other() -> None:
    red = Color((1.0, 0.0, 0.0, 1.0))
    blue = Color((0.0, 0.0, 1.0, 1.0))
    result = red.blend(blue, 1.0)
    assert result.to_rgba() == pytest.approx(blue.to_rgba(), abs=1e-6)


def test_blend_alpha_half_gives_midpoint() -> None:
    red = Color((1.0, 0.0, 0.0, 1.0))
    blue = Color((0.0, 0.0, 1.0, 1.0))
    result = red.blend(blue, 0.5)
    r, g, b, a = result.to_rgba()
    assert r == pytest.approx(0.5, abs=1e-6)
    assert b == pytest.approx(0.5, abs=1e-6)


def test_blend_clamps_channels() -> None:
    c1 = Color((0.8, 0.0, 0.0, 1.0))
    c2 = Color((0.8, 0.0, 0.0, 1.0))
    result = c1.blend(c2, 2.0)
    assert all(0.0 <= v <= 1.0 for v in result.to_rgba())


# ---------------------------------------------------------------------------
# set_opacity
# ---------------------------------------------------------------------------


def test_set_opacity_changes_alpha() -> None:
    c = Color((1.0, 0.0, 0.0, 1.0))
    result = c.set_opacity(0.5)
    assert result.to_rgba()[3] == pytest.approx(0.5, abs=1e-6)


def test_set_opacity_preserves_rgb() -> None:
    c = Color((0.2, 0.4, 0.6, 1.0))
    result = c.set_opacity(0.0)
    r, g, b, _ = result.to_rgba()
    assert (r, g, b) == pytest.approx((0.2, 0.4, 0.6), abs=1e-6)


def test_set_opacity_zero_makes_transparent() -> None:
    c = Color.from_name("red")
    result = c.set_opacity(0.0)
    assert result.to_rgba()[3] == pytest.approx(0.0, abs=1e-6)


def test_set_opacity_original_unchanged() -> None:
    c = Color((1.0, 0.0, 0.0, 1.0))
    c.set_opacity(0.3)
    assert c.to_rgba()[3] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# lighten
# ---------------------------------------------------------------------------


def test_lighten_increases_channel_values() -> None:
    c = Color((0.2, 0.3, 0.4, 1.0))
    result = c.lighten(0.2)
    r, g, b, _ = result.to_rgba()
    assert r == pytest.approx(0.4, abs=1e-6)
    assert g == pytest.approx(0.5, abs=1e-6)
    assert b == pytest.approx(0.6, abs=1e-6)


def test_lighten_clamps_to_one() -> None:
    c = Color((0.9, 0.9, 0.9, 1.0))
    result = c.lighten(0.5)
    r, g, b, _ = result.to_rgba()
    assert r == pytest.approx(1.0, abs=1e-6)
    assert g == pytest.approx(1.0, abs=1e-6)
    assert b == pytest.approx(1.0, abs=1e-6)


def test_lighten_preserves_alpha() -> None:
    c = Color((0.2, 0.2, 0.2, 0.5))
    result = c.lighten(0.1)
    assert result.to_rgba()[3] == pytest.approx(0.5, abs=1e-6)


def test_lighten_zero_amount_returns_same() -> None:
    c = Color((0.3, 0.5, 0.7, 1.0))
    result = c.lighten(0.0)
    assert result.to_rgba() == pytest.approx(c.to_rgba(), abs=1e-6)


# ---------------------------------------------------------------------------
# __eq__ and __hash__
# ---------------------------------------------------------------------------


def test_eq_same_rgba_is_equal() -> None:
    c1 = Color((0.5, 0.5, 0.5, 1.0))
    c2 = Color((0.5, 0.5, 0.5, 1.0))
    assert c1 == c2


def test_eq_different_rgba_is_not_equal() -> None:
    c1 = Color((1.0, 0.0, 0.0, 1.0))
    c2 = Color((0.0, 0.0, 1.0, 1.0))
    assert c1 != c2


def test_hash_equal_colors_have_same_hash() -> None:
    c1 = Color((0.1, 0.2, 0.3, 0.4))
    c2 = Color((0.1, 0.2, 0.3, 0.4))
    assert hash(c1) == hash(c2)
