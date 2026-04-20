from __future__ import annotations

import pytest

from fgx.utilizing import GenericRegistry, GenericSingleton


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_construction_with_valid_type() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    assert s is not None


def test_construction_with_custom_class() -> None:
    class Foo:
        pass

    s: GenericSingleton[Foo] = GenericSingleton(Foo)
    assert s is not None


def test_construction_with_non_type_raises() -> None:
    with pytest.raises(TypeError):
        GenericSingleton("not_a_type")  # type: ignore[arg-type]


def test_construction_with_none_raises() -> None:
    with pytest.raises(TypeError):
        GenericSingleton(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# get_instance
# ---------------------------------------------------------------------------


def test_get_instance_returns_generic_registry() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    reg = s.get_instance()
    assert isinstance(reg, GenericRegistry)


def test_get_instance_registry_has_correct_element_type() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    reg = s.get_instance()
    reg.register("one", 1)
    with pytest.raises(TypeError):
        reg.register("bad", "not_an_int")  # type: ignore[arg-type]


def test_get_instance_returns_same_object_on_repeated_calls() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    reg1 = s.get_instance()
    reg2 = s.get_instance()
    assert reg1 is reg2


def test_get_instance_second_call_sees_previously_registered_entries() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    s.get_instance().register("x", 42)
    assert s.get_instance().get("x") == 42


def test_get_instance_is_lazy_different_singletons_are_independent() -> None:
    s1: GenericSingleton[int] = GenericSingleton(int)
    s2: GenericSingleton[int] = GenericSingleton(int)
    s1.get_instance().register("a", 1)
    assert not s2.get_instance().contains("a")


# ---------------------------------------------------------------------------
# __call__
# ---------------------------------------------------------------------------


def test_call_returns_same_object_as_get_instance() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    assert s() is s.get_instance()


def test_call_before_get_instance_creates_registry() -> None:
    s: GenericSingleton[str] = GenericSingleton(str)
    reg = s()
    assert isinstance(reg, GenericRegistry)


def test_call_twice_returns_same_registry() -> None:
    s: GenericSingleton[str] = GenericSingleton(str)
    assert s() is s()


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------


def test_reset_causes_fresh_registry_on_next_get_instance() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    reg_before = s.get_instance()
    s.reset()
    reg_after = s.get_instance()
    assert reg_before is not reg_after


def test_reset_clears_registered_entries() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    s.get_instance().register("x", 1)
    s.reset()
    assert not s.get_instance().contains("x")


def test_reset_on_unused_singleton_is_safe() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    s.reset()
    reg = s.get_instance()
    assert isinstance(reg, GenericRegistry)


def test_reset_multiple_times_is_safe() -> None:
    s: GenericSingleton[int] = GenericSingleton(int)
    s.get_instance()
    s.reset()
    s.reset()
    assert isinstance(s.get_instance(), GenericRegistry)
