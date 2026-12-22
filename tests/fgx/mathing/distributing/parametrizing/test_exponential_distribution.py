from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.distributing.parametrizing import ExponentialDistribution
from fgx.mathing.randoming import RandomGenerator, set_seed


def test_mean_variance_median_and_mode_match_closed_form_values() -> None:
    distribution = ExponentialDistribution(rate=2.0)

    assert np.allclose(distribution.mean(), np.array([0.5]))
    assert np.allclose(distribution.variance(), np.array([0.25]))
    assert np.allclose(distribution.median(), np.array([np.log(2.0) / 2.0]))
    assert np.allclose(distribution.mode(), np.array([0.0]))


def test_percentiles_match_closed_form_quantiles() -> None:
    distribution = ExponentialDistribution(rate=4.0)

    result = distribution.percentiles([0.25, 0.5, 0.75])
    reference = np.array([-(np.log(1.0 - p)) / 4.0 for p in [0.25, 0.5, 0.75]])

    assert np.allclose(result, reference)


def test_pdf_is_zero_for_negative_points_and_positive_otherwise() -> None:
    distribution = ExponentialDistribution(rate=3.0)

    assert distribution.pdf(np.array([-1.0])) == pytest.approx(0.0)
    assert distribution.pdf(np.array([0.0])) == pytest.approx(3.0)
    assert distribution.pdf(np.array([1.0])) == pytest.approx(3.0 * np.exp(-3.0))


def test_cdf_is_zero_for_negative_points_and_monotonic_otherwise() -> None:
    distribution = ExponentialDistribution(rate=3.0)

    assert distribution.cdf(np.array([-1.0])) == pytest.approx(0.0)
    assert distribution.cdf(np.array([0.0])) == pytest.approx(0.0)
    assert distribution.cdf(np.array([1.0])) == pytest.approx(1.0 - np.exp(-3.0))


def test_max_pdf_matches_density_at_zero() -> None:
    distribution = ExponentialDistribution(rate=5.0)

    assert distribution.max_pdf() == pytest.approx(distribution.pdf(np.array([0.0])))


def test_pdfs_and_cdfs_match_single_point_evaluation() -> None:
    distribution = ExponentialDistribution(rate=2.0)
    points = np.array([-1.0, 0.0, 1.5])

    assert np.allclose(distribution.pdfs(points), [distribution.pdf(np.array([x])) for x in points])
    assert np.allclose(distribution.cdfs(points), [distribution.cdf(np.array([x])) for x in points])


def test_sample_returns_reproducible_positive_column_vector() -> None:
    distribution = ExponentialDistribution(rate=2.0)

    sample1 = distribution.sample(6, RandomGenerator(seed=11))
    sample2 = distribution.sample(6, RandomGenerator(seed=11))

    assert sample1.shape == (6, 1)
    assert np.all(sample1 >= 0.0)
    assert np.allclose(sample1, sample2)


def test_sample_zero_values_returns_empty_column_vector() -> None:
    distribution = ExponentialDistribution(rate=1.0)

    result = distribution.sample(0, RandomGenerator(seed=0))

    assert result.shape == (0, 1)


def test_from_samples_estimates_rate_from_empirical_mean() -> None:
    distribution = ExponentialDistribution.from_samples(np.array([0.25, 0.5, 0.75, 0.5]))

    assert np.allclose(distribution.mean(), np.array([0.5]))


def test_from_samples_accepts_column_vector_data() -> None:
    distribution = ExponentialDistribution.from_samples(np.array([[0.5], [1.0], [1.5]]))

    assert np.allclose(distribution.mean(), np.array([1.0]))


def test_constructor_with_non_positive_rate_raises() -> None:
    with pytest.raises(ValueError):
        ExponentialDistribution(rate=0.0)


def test_percentiles_reject_probability_outside_unit_interval() -> None:
    distribution = ExponentialDistribution(rate=1.0)

    with pytest.raises(ValueError):
        distribution.percentiles([1.1])


def test_from_samples_rejects_empty_data() -> None:
    with pytest.raises(ValueError):
        ExponentialDistribution.from_samples(np.array([]))


def test_from_samples_rejects_negative_data() -> None:
    with pytest.raises(ValueError):
        ExponentialDistribution.from_samples(np.array([0.1, -0.2]))


def test_from_samples_rejects_zero_mean_data() -> None:
    with pytest.raises(ValueError):
        ExponentialDistribution.from_samples(np.array([0.0, 0.0]))


def test_from_samples_rejects_multivariate_data() -> None:
    with pytest.raises(ValueError):
        ExponentialDistribution.from_samples(np.array([[1.0, 2.0], [3.0, 4.0]]))


# ---------------------------------------------------------------------------
# sample: rng resolution (RandomGenerator | int | None)
# ---------------------------------------------------------------------------


def test_sample_with_int_seed_matches_random_generator_with_that_seed() -> None:
    distribution = ExponentialDistribution(rate=2.0)

    assert np.array_equal(distribution.sample(7, 3), distribution.sample(7, RandomGenerator(3)))


def test_sample_without_rng_uses_the_reseedable_default_generator() -> None:
    distribution = ExponentialDistribution(rate=2.0)
    try:
        set_seed(21)
        first = distribution.sample(5)
        set_seed(21)
        second = distribution.sample(5)
    finally:
        set_seed(42)

    assert np.array_equal(first, second)


def test_sample_positional_generator_is_used_as_is() -> None:
    distribution = ExponentialDistribution(rate=2.0)
    rng = RandomGenerator(8)
    first = distribution.sample(4, rng)
    rng.reset()

    assert np.array_equal(distribution.sample(4, rng), first)


def test_sample_rejects_invalid_rng_type() -> None:
    distribution = ExponentialDistribution(rate=2.0)

    with pytest.raises(TypeError):
        distribution.sample(3, "seed")  # type: ignore[arg-type]


def test_sample_rejects_negative_count() -> None:
    distribution = ExponentialDistribution(rate=2.0)

    with pytest.raises(ValueError):
        distribution.sample(-1, RandomGenerator(0))
