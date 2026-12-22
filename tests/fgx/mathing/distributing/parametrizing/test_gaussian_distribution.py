from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pytest

from fgx.mathing.distributing.parametrizing import GaussianDistribution
from fgx.mathing.randoming import RandomGenerator, set_seed


def test_mean_median_and_mode_match_the_distribution_center() -> None:
    distribution = GaussianDistribution(mean=2.0, variance=9.0)

    assert np.allclose(distribution.mean(), np.array([2.0]))
    assert np.allclose(distribution.median(), np.array([2.0]))
    assert np.allclose(distribution.mode(), np.array([2.0]))


def test_variance_matches_the_configured_value() -> None:
    distribution = GaussianDistribution(mean=-1.0, variance=4.0)

    assert np.allclose(distribution.variance(), np.array([4.0]))


def test_percentiles_follow_the_normal_distribution_quantiles() -> None:
    distribution = GaussianDistribution(mean=3.0, variance=4.0)

    result = distribution.percentiles([0.25, 0.5, 0.75])
    reference = np.array([NormalDist(mu=3.0, sigma=2.0).inv_cdf(p) for p in [0.25, 0.5, 0.75]])

    assert np.allclose(result, reference)


def test_pdf_matches_the_closed_form_density() -> None:
    distribution = GaussianDistribution(mean=0.0, variance=1.0)

    assert distribution.pdf(np.array([0.0])) == pytest.approx(1.0 / np.sqrt(2.0 * np.pi))
    assert distribution.pdf(np.array([1.0])) == pytest.approx(np.exp(-0.5) / np.sqrt(2.0 * np.pi))


def test_cdf_matches_the_closed_form_distribution() -> None:
    distribution = GaussianDistribution(mean=0.0, variance=1.0)

    assert distribution.cdf(np.array([0.0])) == pytest.approx(0.5)
    assert distribution.cdf(np.array([1.0])) == pytest.approx(NormalDist().cdf(1.0))


def test_max_pdf_matches_density_at_the_mean() -> None:
    distribution = GaussianDistribution(mean=1.5, variance=0.25)

    assert distribution.max_pdf() == pytest.approx(distribution.pdf(np.array([1.5])))


def test_pdfs_and_cdfs_match_single_point_evaluation() -> None:
    distribution = GaussianDistribution(mean=0.0, variance=1.0)
    points = np.array([-1.0, 0.0, 1.0])

    assert np.allclose(distribution.pdfs(points), [distribution.pdf(np.array([x])) for x in points])
    assert np.allclose(distribution.cdfs(points), [distribution.cdf(np.array([x])) for x in points])


def test_sample_returns_reproducible_column_vector() -> None:
    distribution = GaussianDistribution(mean=0.0, variance=1.0)

    sample1 = distribution.sample(5, RandomGenerator(seed=7))
    sample2 = distribution.sample(5, RandomGenerator(seed=7))

    assert sample1.shape == (5, 1)
    assert np.allclose(sample1, sample2)


def test_sample_zero_values_returns_empty_column_vector() -> None:
    distribution = GaussianDistribution(mean=0.0, variance=1.0)

    result = distribution.sample(0, RandomGenerator(seed=0))

    assert result.shape == (0, 1)


def test_from_samples_estimates_mean_and_variance_from_one_dimensional_data() -> None:
    data = np.array([1.0, 3.0, 5.0, 7.0])

    distribution = GaussianDistribution.from_samples(data)

    assert np.allclose(distribution.mean(), np.array([4.0]))
    assert np.allclose(distribution.variance(), np.array([5.0]))


def test_from_samples_accepts_column_vector_data() -> None:
    data = np.array([[1.0], [2.0], [3.0]])

    distribution = GaussianDistribution.from_samples(data)

    assert np.allclose(distribution.mean(), np.array([2.0]))


def test_constructor_with_non_positive_variance_raises() -> None:
    with pytest.raises(ValueError):
        GaussianDistribution(mean=0.0, variance=0.0)


def test_from_samples_rejects_empty_data() -> None:
    with pytest.raises(ValueError):
        GaussianDistribution.from_samples(np.array([]))


def test_from_samples_rejects_multivariate_data() -> None:
    with pytest.raises(ValueError):
        GaussianDistribution.from_samples(np.array([[1.0, 2.0], [3.0, 4.0]]))


# ---------------------------------------------------------------------------
# sample: rng resolution (RandomGenerator | int | None)
# ---------------------------------------------------------------------------


def test_sample_with_int_seed_matches_random_generator_with_that_seed() -> None:
    distribution = GaussianDistribution(mean=1.0, variance=4.0)

    assert np.array_equal(distribution.sample(7, 3), distribution.sample(7, RandomGenerator(3)))


def test_sample_without_rng_uses_the_reseedable_default_generator() -> None:
    distribution = GaussianDistribution(mean=1.0, variance=4.0)
    try:
        set_seed(21)
        first = distribution.sample(5)
        set_seed(21)
        second = distribution.sample(5)
    finally:
        set_seed(42)

    assert np.array_equal(first, second)


def test_sample_positional_generator_is_used_as_is() -> None:
    distribution = GaussianDistribution(mean=1.0, variance=4.0)
    rng = RandomGenerator(8)
    first = distribution.sample(4, rng)
    rng.reset()

    assert np.array_equal(distribution.sample(4, rng), first)


def test_sample_rejects_invalid_rng_type() -> None:
    distribution = GaussianDistribution(mean=1.0, variance=4.0)

    with pytest.raises(TypeError):
        distribution.sample(3, "seed")  # type: ignore[arg-type]


def test_sample_rejects_negative_count() -> None:
    distribution = GaussianDistribution(mean=1.0, variance=4.0)

    with pytest.raises(ValueError):
        distribution.sample(-1, RandomGenerator(0))
