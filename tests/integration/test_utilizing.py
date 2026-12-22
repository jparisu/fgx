from __future__ import annotations

import pytest

from fgx.utilizing import GenericRegistry, GenericSingleton


def test_generic_registry_is_importable_from_public_module() -> None:
    assert GenericRegistry.__name__ == "GenericRegistry"


def test_generic_singleton_is_importable_from_public_module() -> None:
    assert GenericSingleton.__name__ == "GenericSingleton"


def test_generic_singleton_full_workflow() -> None:
    class Words(GenericRegistry[str], GenericSingleton):
        def __init__(self) -> None:
            super().__init__(str)

    Words().register("a", "alpha", aliases=["aa"])
    Words.get_instance().register("b", "beta")

    assert Words().get("a") == "alpha"
    assert Words().get("aa") == "alpha"
    assert Words().get("b") == "beta"
    assert len(Words()) == 2

    Words.reset_instance()

    assert len(Words()) == 0
    assert not Words().contains("a")


def test_full_workflow_register_get_remove() -> None:
    reg: GenericRegistry[str] = GenericRegistry(str)
    reg.register("en", "hello", aliases=["english", "eng"])
    reg.register("es", "hola", aliases=["spanish"])
    reg.register("de", "hallo")

    assert reg.get("en") == "hello"
    assert reg.get("english") == "hello"
    assert reg.get("eng") == "hello"
    assert reg.get("es") == "hola"
    assert reg.get("spanish") == "hola"
    assert reg.get("de") == "hallo"
    assert len(reg) == 3

    reg.remove("es")
    assert len(reg) == 2
    assert not reg.contains("es")
    assert not reg.contains("spanish")


def test_full_workflow_default_fallback() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    reg.register("one", 1)
    reg.set_default("zero", 0)

    assert reg.get("one") == 1
    assert reg.get("zero") == 0
    assert reg.get("anything_else") == 0
    assert reg.get("anything_else", 99) == 99


def test_full_workflow_alias_management() -> None:
    reg: GenericRegistry[float] = GenericRegistry(float)
    reg.register("pi", 3.14159)
    reg.add_alias("pi", "π")
    reg.add_alias("pi", "pie")

    assert reg.get("π") == 3.14159
    assert reg.get("pie") == 3.14159
    assert set(reg.aliases("pi")) == {"π", "pie"}

    reg.remove("π")
    assert not reg.contains("pi")
    assert not reg.contains("π")
    assert not reg.contains("pie")


def test_full_workflow_type_enforcement() -> None:
    class Animal:
        def __init__(self, name: str) -> None:
            self.name = name

    class Dog(Animal):
        pass

    reg: GenericRegistry[Animal] = GenericRegistry(Animal)
    dog = Dog("Rex")
    reg.register("rex", dog)
    assert reg.get("rex") is dog

    with pytest.raises(TypeError):
        reg.register("bad", "not_an_animal")  # type: ignore[arg-type]


def test_iteration_workflow() -> None:
    reg: GenericRegistry[int] = GenericRegistry(int)
    for i, name in enumerate(["a", "b", "c", "d"]):
        reg.register(name, i, aliases=[f"alias_{name}"])

    assert list(reg) == ["a", "b", "c", "d"]
    assert reg.keys() == ("a", "b", "c", "d")
    assert reg.values() == (0, 1, 2, 3)
    assert len(reg) == 4
