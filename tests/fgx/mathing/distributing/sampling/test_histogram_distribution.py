from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.distributing.sampling import HistogramDistribution
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.mathing.randoming import RandomGenerator, set_seed


def _samples_1d() -> np.ndarray:
    return np.array([0.1, 0.2, 0.9])


def _samples_2d() -> np.ndarray:
    return np.array([[0.1, 0.1], [0.2, 0.2], [0.9, 0.9]])


def _locality_1d() -> MarginalLocality:
    return MarginalLocality(
        bin_limits=[np.array([0.0, 0.5, 1.0])],
        smoothness=0.0,
    )


def _locality_2d() -> MarginalLocality:
    return MarginalLocality(
        bin_limits=[np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.5, 1.0])],
        smoothness=0.0,
    )


def test_constructor_stores_samples_and_locality() -> None:
    distribution = HistogramDistribution(_samples_1d(), _locality_1d())

    assert distribution.samples.shape == (3, 1)
    assert distribution.locality is not None


def test_mean_variance_median_and_percentiles_match_empirical_values() -> None:
    distribution = HistogramDistribution(_samples_1d(), _locality_1d())

    assert np.allclose(distribution.mean(), np.array([0.4]))
    assert np.allclose(distribution.variance(), np.array([np.var(_samples_1d())]))
    assert np.allclose(distribution.median(), np.array([0.2]))
    assert np.allclose(distribution.percentiles([0.0, 0.5, 1.0]), np.array([0.1, 0.2, 0.9]))


def test_mode_is_selected_from_the_highest_density_bin() -> None:
    distribution = HistogramDistribution(_samples_1d(), _locality_1d())

    assert np.allclose(distribution.mode(), np.array([0.1]))


def test_pdf_uses_bin_counts_and_bin_width() -> None:
    distribution = HistogramDistribution(_samples_1d(), _locality_1d())

    assert distribution.pdf(np.array([0.15])) == pytest.approx(2.0 / (3.0 * 0.5))
    assert distribution.pdf(np.array([0.75])) == pytest.approx(1.0 / (3.0 * 0.5))


def test_pdf_returns_zero_outside_supported_bins() -> None:
    distribution = HistogramDistribution(_samples_1d(), _locality_1d())

    assert distribution.pdf(np.array([-1.0])) == pytest.approx(0.0)


def test_cdf_uses_empirical_sample_proportions() -> None:
    distribution = HistogramDistribution(_samples_1d(), _locality_1d())

    assert distribution.cdf(np.array([0.15])) == pytest.approx(1.0 / 3.0)
    assert distribution.cdf(np.array([0.20])) == pytest.approx(2.0 / 3.0)
    assert distribution.cdf(np.array([1.0])) == pytest.approx(1.0)


def test_max_pdf_matches_the_densest_bin() -> None:
    distribution = HistogramDistribution(_samples_1d(), _locality_1d())

    assert distribution.max_pdf() == pytest.approx(distribution.pdf(np.array([0.15])))


def test_pdfs_and_cdfs_match_single_point_evaluation() -> None:
    distribution = HistogramDistribution(_samples_1d(), _locality_1d())
    points = np.array([0.15, 0.75, 1.5])

    assert np.allclose(distribution.pdfs(points), [distribution.pdf(np.array([x])) for x in points])
    assert np.allclose(distribution.cdfs(points), [distribution.cdf(np.array([x])) for x in points])


def test_sample_returns_reproducible_rows_from_stored_samples() -> None:
    distribution = HistogramDistribution(_samples_2d(), _locality_2d())

    sample1 = distribution.sample(5, RandomGenerator(seed=9))
    sample2 = distribution.sample(5, RandomGenerator(seed=9))

    assert sample1.shape == (5, 2)
    assert np.allclose(sample1, sample2)
    assert all(any(np.allclose(row, source) for source in distribution.samples) for row in sample1)


def test_sample_zero_rows_returns_empty_matrix_with_feature_dimension() -> None:
    distribution = HistogramDistribution(_samples_2d(), _locality_2d())

    result = distribution.sample(0, RandomGenerator(seed=0))

    assert result.shape == (0, 2)


def test_multidimensional_pdf_uses_hypervolume() -> None:
    distribution = HistogramDistribution(_samples_2d(), _locality_2d())

    assert distribution.pdf(np.array([0.15, 0.15])) == pytest.approx(2.0 / (3.0 * 0.25))


def test_constructor_rejects_empty_samples() -> None:
    with pytest.raises(ValueError):
        HistogramDistribution(np.array([]), _locality_1d())


def test_constructor_rejects_non_locality_argument() -> None:
    with pytest.raises(TypeError):
        HistogramDistribution(_samples_1d(), locality="not-a-locality")  # type: ignore[arg-type]


def test_constructor_rejects_dimension_mismatch_with_locality() -> None:
    with pytest.raises(ValueError):
        HistogramDistribution(_samples_2d(), _locality_1d())


def test_pdf_rejects_incompatible_point_dimension() -> None:
    distribution = HistogramDistribution(_samples_1d(), _locality_1d())

    with pytest.raises(ValueError):
        distribution.pdf(np.array([0.1, 0.2]))


# ---------------------------------------------------------------------------
# sample: rng resolution (RandomGenerator | int | None)
# ---------------------------------------------------------------------------


def test_sample_with_int_seed_matches_random_generator_with_that_seed() -> None:
    distribution = HistogramDistribution(_samples_2d(), _locality_2d())

    assert np.array_equal(distribution.sample(7, 3), distribution.sample(7, RandomGenerator(3)))


def test_sample_without_rng_uses_the_reseedable_default_generator() -> None:
    distribution = HistogramDistribution(_samples_2d(), _locality_2d())
    try:
        set_seed(21)
        first = distribution.sample(5)
        set_seed(21)
        second = distribution.sample(5)
    finally:
        set_seed(42)

    assert np.array_equal(first, second)


def test_sample_positional_generator_is_used_as_is() -> None:
    distribution = HistogramDistribution(_samples_2d(), _locality_2d())
    rng = RandomGenerator(8)
    first = distribution.sample(4, rng)
    rng.reset()

    assert np.array_equal(distribution.sample(4, rng), first)


def test_sample_rejects_invalid_rng_type() -> None:
    distribution = HistogramDistribution(_samples_2d(), _locality_2d())

    with pytest.raises(TypeError):
        distribution.sample(3, "seed")  # type: ignore[arg-type]


def test_sample_rejects_negative_count() -> None:
    distribution = HistogramDistribution(_samples_2d(), _locality_2d())

    with pytest.raises(ValueError):
        distribution.sample(-1, RandomGenerator(0))
