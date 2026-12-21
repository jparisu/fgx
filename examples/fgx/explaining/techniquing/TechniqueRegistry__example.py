"""The techniques by name: what a figure accepts, with short aliases."""

from fgx.explaining.techniquing import TechniqueRegistry, build_default_registry

for name in TechniqueRegistry.keys():
    print(f"{name:12}", type(TechniqueRegistry.get(name)).__name__, TechniqueRegistry.aliases(name))
mine = build_default_registry()  # a fresh one, to add techniques of your own
print(len(mine), "techniques,", mine is TechniqueRegistry)
