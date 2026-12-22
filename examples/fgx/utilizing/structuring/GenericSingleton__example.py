"""A class with one instance: inherit from GenericSingleton and every call returns it."""

from fgx.utilizing.structuring import GenericRegistry, GenericSingleton


class Palette(GenericRegistry[str], GenericSingleton):
    """One registry of colour codes, shared by every caller."""

    def __init__(self) -> None:
        super().__init__(str)


Palette().register("pdp", "#1f62b0")  # built on the first call
Palette.get_instance().register("lpdp", "#2b8a3e")
print(Palette().keys(), Palette() is Palette.get_instance())

Palette.reset_instance()  # a fresh, empty registry on the next call (for tests)
print(len(Palette()))
