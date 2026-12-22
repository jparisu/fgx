"""A seeded random generator: every draw of fgx goes through one, so a seed reproduces a run."""

from fgx.mathing.randoming import RandomGenerator

rng = RandomGenerator(42)
print(rng.seed, rng.rand(3).round(4))
print(rng.normal(0.0, 1.0, 3).round(4), rng.integers(0, 10, 5))
rng.reset()  # back to the start: the same numbers again
print(rng.rand(3).round(4))
print(RandomGenerator(42).permutation(6))
