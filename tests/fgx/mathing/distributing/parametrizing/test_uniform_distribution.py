from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.distributing.parametrizing import UniformDistribution
from fgx.mathing.randoming import RandomGenerator, set_seed


def test_mean_median_and_mode_match_interval_midpoint() -> None:
    distribution = UniformDistribution(lower=-2.0, upper=6.0)

    assert np.allclose(distribution.mean(), np.array([2.0]))
    assert np.allclose(distribution.median(), np.array([2.0]))
    assert np.allclose(distribution.mode(), np.array([2.0]))


def test_variance_matches_closed_form_value() -> None:
    distribution = UniformDistribution(lower=1.0, upper=5.0)

    assert np.allclose(distribution.variance(), np.array([(5.0 - 1.0) ** 2 / 12.0]))


def test_percentiles_match_linear_interpolation_on_the_interval() -> None:
    distribution = UniformDistribution(lower=10.0, upper=14.0)

    result = distribution.percentiles([0.0, 0.5, 1.0])

    assert np.allclose(result, np.array([10.0, 12.0, 14.0]))


def test_pdf_is_constant_inside_and_zero_outside() -> None:
    distribution = UniformDistribution(lower=2.0, upper=6.0)

    assert distribution.pdf(np.array([2.5])) == pytest.approx(0.25)
    assert distribution.pdf(np.array([5.5])) == pytest.approx(0.25)
    assert distribution.pdf(np.array([1.5])) == pytest.approx(0.0)


def test_cdf_is_piecewise_linear() -> None:
    distribution = UniformDistribution(lower=2.0, upper=6.0)

    assert distribution.cdf(np.array([1.0])) == pytest.approx(0.0)
    assert distribution.cdf(np.array([4.0])) == pytest.approx(0.5)
    assert distribution.cdf(np.array([7.0])) == pytest.approx(1.0)


def test_max_pdf_matches_interval_density() -> None:
    distribution = UniformDistribution(lower=2.0, upper=6.0)

    assert distribution.max_pdf() == pytest.approx(0.25)


def test_pdfs_and_cdfs_match_single_point_evaluation() -> None:
    distribution = UniformDistribution(lower=0.0, upper=2.0)
    points = np.array([-1.0, 0.5, 3.0])

    assert np.allclose(distribution.pdfs(points), [distribution.pdf(np.array([x])) for x in points])
    assert np.allclose(distribution.cdfs(points), [distribution.cdf(np.array([x])) for x in points])


def test_sample_returns_reproducible_bounded_column_vector() -> None:
    distribution = UniformDistribution(lower=-1.0, upper=1.0)

    sample1 = distribution.sample(6, RandomGenerator(seed=5))
    sample2 = distribution.sample(6, RandomGenerator(seed=5))

    assert sample1.shape == (6, 1)
    assert np.all((-1.0 <= sample1) & (sample1 <= 1.0))
    assert np.allclose(sample1, sample2)


def test_sample_zero_values_returns_empty_column_vector() -> None:
    distribution = UniformDistribution(lower=0.0, upper=1.0)

    result = distribution.sample(0, RandomGenerator(seed=0))

    assert result.shape == (0, 1)


def test_from_samples_uses_observed_bounds() -> None:
    distribution = UniformDistribution.from_samples(np.array([4.0, 1.0, 3.0, 2.0]))

    assert np.allclose(distribution.percentiles([0.0, 1.0]), np.array([1.0, 4.0]))


def test_from_samples_accepts_column_vector_data() -> None:
    distribution = UniformDistribution.from_samples(np.array([[1.5], [2.5], [3.5]]))

    assert np.allclose(distribution.mean(), np.array([2.5]))


def test_constructor_with_non_increasing_bounds_raises() -> None:
    with pytest.raises(ValueError):
        UniformDistribution(lower=1.0, upper=1.0)


def test_from_samples_rejects_empty_data() -> None:
    with pytest.raises(ValueError):
        UniformDistribution.from_samples(np.array([]))


def test_from_samples_rejects_constant_data() -> None:
    with pytest.raises(ValueError):
        UniformDistribution.from_samples(np.array([2.0, 2.0, 2.0]))


def test_from_samples_rejects_multivariate_data() -> None:
    with pytest.raises(ValueError):
        UniformDistribution.from_samples(np.array([[1.0, 2.0], [3.0, 4.0]]))


# ---------------------------------------------------------------------------
# sample: rng resolution (RandomGenerator | int | None)
# ---------------------------------------------------------------------------


def test_sample_with_int_seed_matches_random_generator_with_that_seed() -> None:
    distribution = UniformDistribution(lower=-1.0, upper=2.0)

    assert np.array_equal(distribution.sample(7, 3), distribution.sample(7, RandomGenerator(3)))


def test_sample_without_rng_uses_the_reseedable_default_generator() -> None:
    distribution = UniformDistribution(lower=-1.0, upper=2.0)
    try:
        set_seed(21)
        first = distribution.sample(5)
        set_seed(21)
        second = distribution.sample(5)
    finally:
        set_seed(42)

    assert np.array_equal(first, second)


def test_sample_positional_generator_is_used_as_is() -> None:
    distribution = UniformDistribution(lower=-1.0, upper=2.0)
    rng = RandomGenerator(8)
    first = distribution.sample(4, rng)
    rng.reset()

    assert np.array_equal(distribution.sample(4, rng), first)


def test_sample_rejects_invalid_rng_type() -> None:
    distribution = UniformDistribution(lower=-1.0, upper=2.0)

    with pytest.raises(TypeError):
        distribution.sample(3, "seed")  # type: ignore[arg-type]


def test_sample_rejects_negative_count() -> None:
    distribution = UniformDistribution(lower=-1.0, upper=2.0)

    with pytest.raises(ValueError):
        distribution.sample(-1, RandomGenerator(0))
