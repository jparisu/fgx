import numpy as np

from fgx.mathing.kerneling.Bandwidth import Bandwidth
from fgx.mathing.kerneling.kerneling import GaussianKernel
from fgx.mathing.localiting.locality import (
    CategoricalLocality,
    DeltaLocality,
    KernelLocality,
    MarginalLocality,
    MultidimensionalLocality,
    NonLocality,
    UniformLocality,
)
from fgx.mathing.localiting.MarginalDivision import MarginalDivision
from fgx.mathing.randoming.RandomGenerator import RandomGenerator


def test_marginal_division_indexing_and_neighbors() -> None:
    division = MarginalDivision.from_bins(n_bins=4, min_limit=0.0, max_limit=4.0)

    assert len(division) == 4
    assert division.get_bin_index(-1.0) == 0
    assert division.get_bin_index(5.0) == 3
    assert division.are_neighbors(0.2, 0.8)
    assert not division.are_neighbors(0.2, 1.2)


def test_localities_behave_as_expected() -> None:
    x = np.array([1.0, 0.0])
    y = np.array([1.0, 1.0])

    assert UniformLocality()(x, y) == 1.0
    assert NonLocality()(x, y) == 0.0
    assert DeltaLocality(threshold=2.0)(x, y) == 1.0
    assert CategoricalLocality(w=0.25)(np.array([1]), np.array([2])) == 0.25

    kernel = GaussianKernel(Bandwidth.build_univariate(1.0))
    kernel_loc = KernelLocality(kernel)
    assert kernel_loc(np.array([0.0]), np.array([0.0])) > 0

    marginal = MarginalDivision.from_bins(n_bins=2, min_limit=0.0, max_limit=2.0)
    marginal_loc = MarginalLocality(marginal)
    assert marginal_loc(np.array([0.2]), np.array([0.7])) == 1.0

    multi = MultidimensionalLocality([UniformLocality(), NonLocality()])
    assert multi(x, y) == 0.0


def test_random_generator_deterministic_seed_and_from_pdf() -> None:
    rng1 = RandomGenerator(seed=123)
    rng2 = RandomGenerator(seed=123)

    assert rng1.rand() == rng2.rand()
    assert rng1.randint(0, 10) == rng2.randint(0, 10)

    samples = rng1.from_pdf([0.1, 0.9], n=20)
    assert len(samples) == 20
    assert set(samples).issubset({0, 1})
