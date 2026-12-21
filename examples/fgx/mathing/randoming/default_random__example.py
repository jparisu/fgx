"""The library-wide generator, and how an rng argument becomes a generator."""

from fgx.mathing.randoming import RandomGenerator, get_default_rng, resolve_rng, set_seed

set_seed(3)
print(get_default_rng().rand(2).round(4))
set_seed(3)
print(get_default_rng().rand(2).round(4))  # the same numbers
print(resolve_rng(None) is get_default_rng())  # None: the library-wide generator
print(resolve_rng(5).seed)  # an int: a new generator with that seed
mine = RandomGenerator(9)
print(resolve_rng(mine) is mine)  # a generator: used as it is
