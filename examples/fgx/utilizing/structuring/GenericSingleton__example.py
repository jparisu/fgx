"""One registry, created on first use and shared by every caller."""

from fgx.utilizing.structuring import GenericSingleton

COLORS = GenericSingleton(str)  # module level: every import sees the same registry

COLORS().register("pdp", "#1f62b0")  # calling it returns the registry
COLORS.get_instance().register("lpdp", "#2b8a3e")
print(COLORS().keys(), COLORS() is COLORS.get_instance())

COLORS.reset()  # a fresh, empty registry on the next use (for tests)
print(len(COLORS()))
