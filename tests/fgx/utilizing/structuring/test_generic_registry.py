from __future__ import annotations

import pytest

from fgx.utilizing import GenericRegistry


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_construction_with_valid_type() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    assert len(reg) == 0


def test_construction_with_class_type() -> None:
    class Foo:
        pass

    reg: GenericRegistry[Foo] = GenericRegistry(Foo)
    assert len(reg) == 0


def test_construction_with_non_type_raises() -> None:
    with pytest.raises(TypeError):
        GenericRegistry("not_a_type")  # type: ignore[arg-type]


def test_construction_with_none_raises() -> None:
    with pytest.raises(TypeError):
        GenericRegistry(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# register
# ---------------------------------------------------------------------------


def test_register_stores_value_under_canonical_key() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("one", 1)
    assert reg.get("one") == 1


def test_register_multiple_entries_preserves_insertion_order() -> None:
    reg: GenericRegistry[str] = GenericRegistry(str)
    reg.register("a", "alpha")
    reg.register("b", "beta")
    reg.register("c", "gamma")
    assert reg.keys() == ("a", "b", "c")


def test_register_with_aliases_makes_aliases_resolvable() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("one", 1, aliases=["uno", "ein"])
    assert reg.get("uno") == 1
    assert reg.get("ein") == 1


def test_register_wrong_type_raises_type_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    with pytest.raises(TypeError):
        reg.register("x", "not_an_int")  # type: ignore[arg-type]


def test_register_duplicate_canonical_key_raises_key_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1)
    with pytest.raises(KeyError):
        reg.register("x", 2)


def test_register_duplicate_alias_raises_key_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("a", 1, aliases=["shared"])
    with pytest.raises(KeyError):
        reg.register("b", 2, aliases=["shared"])


def test_register_alias_matching_existing_canonical_key_raises() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("a", 1)
    with pytest.raises(KeyError):
        reg.register("b", 2, aliases=["a"])


# ---------------------------------------------------------------------------
# get
# ---------------------------------------------------------------------------


def test_get_by_canonical_key() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 42)
    assert reg.get("x") == 42


def test_get_by_alias() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 42, aliases=["ex"])
    assert reg.get("ex") == 42


def test_get_with_per_call_default_on_miss() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    result = reg.get("missing", 99)
    assert result == 99


def test_get_with_class_level_default_on_miss() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.set_default("fallback", 0)
    assert reg.get("missing") == 0


def test_get_per_call_default_takes_priority_over_class_default() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.set_default("fallback", 0)
    assert reg.get("missing", 99) == 99


def test_get_no_default_raises_key_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    with pytest.raises(KeyError):
        reg.get("missing")


def test_get_found_key_ignores_default() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 5)
    assert reg.get("x", 999) == 5


# ---------------------------------------------------------------------------
# set_default
# ---------------------------------------------------------------------------


def test_set_default_registers_entry_and_is_reachable_by_key() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.set_default("zero", 0)
    assert reg.get("zero") == 0


def test_set_default_replaces_previous_default() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.set_default("first", 1)
    reg.set_default("second", 2)
    assert reg.get("missing") == 2


def test_set_default_wrong_type_raises_type_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    with pytest.raises(TypeError):
        reg.set_default("bad", "not_int")  # type: ignore[arg-type]


def test_set_default_duplicate_key_raises_key_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.set_default("x", 1)
    with pytest.raises(KeyError):
        reg.set_default("x", 2)


# ---------------------------------------------------------------------------
# remove
# ---------------------------------------------------------------------------


def test_remove_by_canonical_key() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1)
    reg.remove("x")
    assert not reg.contains("x")


def test_remove_clears_all_aliases() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1, aliases=["a", "b"])
    reg.remove("x")
    assert not reg.contains("a")
    assert not reg.contains("b")


def test_remove_by_alias_removes_entry_and_aliases() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1, aliases=["alias_x"])
    reg.remove("alias_x")
    assert not reg.contains("x")
    assert not reg.contains("alias_x")


def test_remove_decrements_len() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1)
    reg.register("y", 2)
    reg.remove("x")
    assert len(reg) == 1


def test_remove_missing_key_raises_key_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    with pytest.raises(KeyError):
        reg.remove("missing")


# ---------------------------------------------------------------------------
# add_alias
# ---------------------------------------------------------------------------


def test_add_alias_makes_entry_reachable_by_new_name() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 42)
    reg.add_alias("x", "ex")
    assert reg.get("ex") == 42


def test_add_alias_via_existing_alias_as_target() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 42, aliases=["ex"])
    reg.add_alias("ex", "eks")
    assert reg.get("eks") == 42


def test_add_alias_missing_key_raises_key_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    with pytest.raises(KeyError):
        reg.add_alias("missing", "new_alias")


def test_add_alias_collision_raises_key_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("a", 1, aliases=["taken"])
    reg.register("b", 2)
    with pytest.raises(KeyError):
        reg.add_alias("b", "taken")


# ---------------------------------------------------------------------------
# aliases
# ---------------------------------------------------------------------------


def test_aliases_returns_empty_tuple_when_none_set() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1)
    assert reg.aliases("x") == ()


def test_aliases_returns_all_bound_aliases() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1, aliases=["a", "b"])
    assert set(reg.aliases("x")) == {"a", "b"}


def test_aliases_unknown_canonical_key_raises() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    with pytest.raises(KeyError):
        reg.aliases("missing")


def test_aliases_rejects_alias_as_argument() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1, aliases=["ax"])
    with pytest.raises(KeyError):
        reg.aliases("ax")


# ---------------------------------------------------------------------------
# contains / __contains__
# ---------------------------------------------------------------------------


def test_contains_canonical_key() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1)
    assert reg.contains("x") is True


def test_contains_alias() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1, aliases=["ax"])
    assert reg.contains("ax") is True


def test_contains_missing_returns_false() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    assert reg.contains("missing") is False


def test_in_operator_delegates_to_contains() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 1, aliases=["ax"])
    assert "x" in reg
    assert "ax" in reg
    assert "missing" not in reg


# ---------------------------------------------------------------------------
# __len__
# ---------------------------------------------------------------------------


def test_len_empty_registry() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    assert len(reg) == 0


def test_len_counts_canonical_entries_only() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("a", 1, aliases=["aa", "aaa"])
    reg.register("b", 2)
    assert len(reg) == 2


def test_len_after_remove() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("a", 1)
    reg.register("b", 2)
    reg.remove("a")
    assert len(reg) == 1


# ---------------------------------------------------------------------------
# __getitem__
# ---------------------------------------------------------------------------


def test_getitem_by_canonical_key() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 7)
    assert reg["x"] == 7


def test_getitem_by_alias() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 7, aliases=["ex"])
    assert reg["ex"] == 7


def test_getitem_missing_raises_key_error() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    with pytest.raises(KeyError):
        _ = reg["missing"]


# ---------------------------------------------------------------------------
# __iter__ / keys / values
# ---------------------------------------------------------------------------


def test_iter_yields_canonical_keys_in_insertion_order() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("c", 3)
    reg.register("a", 1)
    reg.register("b", 2)
    assert list(reg) == ["c", "a", "b"]


def test_keys_returns_tuple_in_insertion_order() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 10)
    reg.register("y", 20)
    assert reg.keys() == ("x", "y")


def test_keys_does_not_include_aliases() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 10, aliases=["ex", "eks"])
    assert reg.keys() == ("x",)


def test_values_returns_tuple_in_canonical_key_order() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 10)
    reg.register("y", 20)
    assert reg.values() == (10, 20)


def test_values_does_not_duplicate_for_aliases() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("x", 10, aliases=["ex"])
    assert reg.values() == (10,)
