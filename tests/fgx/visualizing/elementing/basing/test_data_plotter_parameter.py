"""Unit tests for DataPlotterParameter machinery using a stub subclass."""

from __future__ import annotations

import pytest

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing import DataPlotterParameter


class StubParameter(DataPlotterParameter):
    """Concrete stub exercising the base machinery."""

    def __init__(
        self,
        color: Color | None = None,
        size: float | None = None,
        marker: str | None = None,
    ) -> None:
        self.color = color
        self.size = size
        self.marker = marker

    @classmethod
    def attributes(cls) -> dict[str, type]:
        return {"color": Color, "size": float, "marker": str}

    @classmethod
    def aliases(cls) -> dict[str, str]:
        return {"c": "color", "s": "size"}

    @classmethod
    def _matplotlib_keys(cls) -> dict[str, str]:
        return {"size": "markersize"}


RED = Color.from_name("red")


# ---------------------------------------------------------------------------
# from_dict
# ---------------------------------------------------------------------------


def test_from_dict_canonical_keys() -> None:
    p = StubParameter.from_dict({"color": RED, "size": 3.0})
    assert p.color == RED
    assert p.size == 3.0
    assert p.marker is None


def test_from_dict_resolves_aliases() -> None:
    p = StubParameter.from_dict({"c": RED, "s": 5.0})
    assert p.color == RED
    assert p.size == 5.0


def test_from_dict_empty_gives_all_none() -> None:
    p = StubParameter.from_dict({})
    assert (p.color, p.size, p.marker) == (None, None, None)


def test_from_dict_unknown_key_raises() -> None:
    with pytest.raises(KeyError):
        StubParameter.from_dict({"nonexistent": 1})


# ---------------------------------------------------------------------------
# update
# ---------------------------------------------------------------------------


def test_update_sets_attributes_in_place() -> None:
    p = StubParameter()
    p.update({"color": RED, "marker": "o"})
    assert p.color == RED
    assert p.marker == "o"


def test_update_alias_and_int_accepted_for_float() -> None:
    p = StubParameter()
    p.update({"s": 4})  # int is a valid float
    assert p.size == 4


def test_update_none_value_is_allowed() -> None:
    p = StubParameter(color=RED)
    p.update({"color": None})
    assert p.color is None


def test_update_wrong_type_raises() -> None:
    p = StubParameter()
    with pytest.raises(TypeError):
        p.update({"size": "not a number"})


def test_update_bool_rejected_for_float() -> None:
    p = StubParameter()
    with pytest.raises(TypeError):
        p.update({"size": True})


# ---------------------------------------------------------------------------
# merge_defaults
# ---------------------------------------------------------------------------


def test_merge_defaults_fills_none_from_other() -> None:
    primary = StubParameter(color=RED)
    other = StubParameter(color=Color.from_name("blue"), size=9.0, marker="x")
    merged = primary.merge_defaults(other)
    assert merged.color == RED  # primary wins
    assert merged.size == 9.0  # filled from other
    assert merged.marker == "x"


def test_merge_defaults_primary_fully_set_ignores_other() -> None:
    primary = StubParameter(color=RED, size=1.0, marker="o")
    other = StubParameter(color=Color.from_name("blue"), size=9.0, marker="x")
    merged = primary.merge_defaults(other)
    assert (merged.color, merged.size, merged.marker) == (RED, 1.0, "o")


def test_merge_defaults_both_none() -> None:
    merged = StubParameter().merge_defaults(StubParameter())
    assert (merged.color, merged.size, merged.marker) == (None, None, None)


def test_merge_defaults_does_not_mutate_operands() -> None:
    primary = StubParameter(color=RED)
    other = StubParameter(size=9.0)
    primary.merge_defaults(other)
    assert primary.size is None
    assert other.color is None


# ---------------------------------------------------------------------------
# to_matplotlib / to_plotly
# ---------------------------------------------------------------------------


def test_to_matplotlib_omits_none_and_renames_keys() -> None:
    p = StubParameter(color=RED, size=3.0)
    result = p.to_matplotlib()
    assert result == {"color": RED.to_rgba(), "markersize": 3.0}


def test_to_matplotlib_empty_when_all_none() -> None:
    assert StubParameter().to_matplotlib() == {}


def test_to_plotly_converts_color_to_rgba_string() -> None:
    p = StubParameter(color=RED, marker="o")
    result = p.to_plotly()
    assert result["marker"] == "o"
    assert result["color"].startswith("rgba(")


def test_to_plotly_omits_none() -> None:
    p = StubParameter(size=2.0)
    assert p.to_plotly() == {"size": 2.0}
