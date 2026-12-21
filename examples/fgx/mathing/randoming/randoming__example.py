"""Seeded random numbers: one seed draws the same numbers, and every rng argument resolves here."""

from fgx.mathing.randoming import RandomGenerator, get_default_rng, resolve_rng, set_seed

a, b = RandomGenerator(7), RandomGenerator(7)
print(a.rand(3).round(4), b.rand(3).round(4))  # the same numbers

print(resolve_rng(7).rand(2).round(4))  # an int becomes a new seeded generator
print(resolve_rng(None) is get_default_rng())  # None means the library-wide generator

set_seed(1)  # re-seed the library-wide generator
print(get_default_rng().rand(2).round(4))
