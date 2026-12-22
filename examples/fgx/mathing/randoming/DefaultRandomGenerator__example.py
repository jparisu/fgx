"""The generator every rng=None uses: one RandomGenerator shared by the whole process."""

from fgx.mathing.randoming import DefaultRandomGenerator, RandomGenerator, resolve_rng, set_seed

default = DefaultRandomGenerator()
print(default is DefaultRandomGenerator(), resolve_rng(None) is default)  # one shared generator
set_seed(3)  # re-seeds it in place
print(default.seed, default.rand(2).round(4), RandomGenerator(3).rand(2).round(4))
