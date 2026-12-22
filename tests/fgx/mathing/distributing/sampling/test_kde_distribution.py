from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.distributing.sampling import KDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, EpanechnikovKernel, GaussianKernel
from fgx.mathing.randoming import RandomGenerator, set_seed


def _samples_1d() -> np.ndarray:
    return np.array([0.0, 1.0, 2.0])


def _samples_2d() -> np.ndarray:
    return np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])


def _kernel_1d() -> GaussianKernel:
    return GaussianKernel(Bandwidth.from_value(1.0))


def _kernel_2d() -> GaussianKernel:
    return GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0])))


def test_constructor_stores_samples_and_kernel() -> None:
    distribution = KDEDistribution(_samples_1d(), _kernel_1d())

    assert distribution.samples.shape == (3, 1)
    assert distribution.kernel is not None


def test_mean_variance_median_mode_and_percentiles_match_empirical_values() -> None:
    distribution = KDEDistribution(_samples_1d(), _kernel_1d())

    assert np.allclose(distribution.mean(), np.array([1.0]))
    assert np.allclose(distribution.variance(), np.array([np.var(_samples_1d())]))
    assert np.allclose(distribution.median(), np.array([1.0]))
    assert np.allclose(distribution.mode(), np.array([1.0]))
    assert np.allclose(distribution.percentiles([0.0, 0.5, 1.0]), np.array([0.0, 1.0, 2.0]))


def test_pdf_is_the_average_kernel_density_over_stored_samples() -> None:
    distribution = KDEDistribution(_samples_1d(), _kernel_1d())
    point = np.array([1.0])
    expected = np.mean(
        [distribution.kernel.locality(sample, point) for sample in distribution.samples]
    )

    assert distribution.pdf(point) == pytest.approx(float(expected))


def test_cdf_uses_empirical_sample_proportions() -> None:
    distribution = KDEDistribution(_samples_1d(), _kernel_1d())

    assert distribution.cdf(np.array([0.5])) == pytest.approx(1.0 / 3.0)
    assert distribution.cdf(np.array([1.0])) == pytest.approx(2.0 / 3.0)
    assert distribution.cdf(np.array([3.0])) == pytest.approx(1.0)


def test_max_pdf_matches_density_at_the_selected_mode() -> None:
    distribution = KDEDistribution(_samples_1d(), _kernel_1d())

    assert distribution.max_pdf() == pytest.approx(distribution.pdf(distribution.mode()))


def test_pdfs_and_cdfs_match_single_point_evaluation() -> None:
    distribution = KDEDistribution(_samples_1d(), _kernel_1d())
    points = np.array([0.0, 1.0, 3.0])

    assert np.allclose(distribution.pdfs(points), [distribution.pdf(np.array([x])) for x in points])
    assert np.allclose(distribution.cdfs(points), [distribution.cdf(np.array([x])) for x in points])


def test_pdfs_vectorized_matches_scalar_locality_loop_2d() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())
    points = np.array([[0.5, 0.5], [1.0, 2.0], [2.0, 0.0]])

    expected = [
        float(
            np.mean(
                [distribution.kernel.locality(sample, point) for sample in distribution.samples]
            )
        )
        for point in points
    ]

    assert np.allclose(distribution.pdfs(points), expected)


def test_sample_draws_reproducible_points_from_the_gaussian_kde() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())

    sample1 = distribution.sample(6, RandomGenerator(seed=13))
    sample2 = distribution.sample(6, RandomGenerator(seed=13))

    assert sample1.shape == (6, 2)
    assert np.allclose(sample1, sample2)
    assert np.all(np.isfinite(sample1))
    # Gaussian KDE sampling adds kernel noise, so points are the smoothed density,
    # not the raw stored rows.
    assert not all(
        any(np.allclose(row, source) for source in distribution.samples) for row in sample1
    )


def test_sample_mean_approximates_data_mean_for_gaussian_kde() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())

    drawn = distribution.sample(4000, RandomGenerator(seed=7))

    # Gaussian kernel noise is zero-mean, so the sample mean tracks the data mean.
    assert np.allclose(drawn.mean(axis=0), distribution.samples.mean(axis=0), atol=0.15)


def test_sample_falls_back_to_bootstrap_for_non_gaussian_kernels() -> None:
    kernel = EpanechnikovKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0])))
    distribution = KDEDistribution(_samples_2d(), kernel)

    drawn = distribution.sample(6, RandomGenerator(seed=13))

    # No kernel-specific jitter is implemented, so rows are resampled data points.
    assert all(any(np.allclose(row, source) for source in distribution.samples) for row in drawn)


def test_sample_zero_rows_returns_empty_matrix_with_feature_dimension() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())

    result = distribution.sample(0, RandomGenerator(seed=0))

    assert result.shape == (0, 2)


def test_multidimensional_mean_and_cdf_support_vector_points() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())

    assert np.allclose(distribution.mean(), np.array([1.0, 1.0]))
    assert distribution.cdf(np.array([1.0, 1.0])) == pytest.approx(2.0 / 3.0)


def test_constructor_rejects_empty_samples() -> None:
    with pytest.raises(ValueError):
        KDEDistribution(np.array([]), _kernel_1d())


def test_constructor_rejects_non_kernel_argument() -> None:
    with pytest.raises(TypeError):
        KDEDistribution(_samples_1d(), kernel="not-a-kernel")  # type: ignore[arg-type]


def test_constructor_rejects_dimension_mismatch_with_kernel() -> None:
    with pytest.raises(ValueError):
        KDEDistribution(_samples_2d(), _kernel_1d())


def test_pdf_rejects_incompatible_point_dimension() -> None:
    distribution = KDEDistribution(_samples_1d(), _kernel_1d())

    with pytest.raises(ValueError):
        distribution.pdf(np.array([0.0, 1.0]))


# ---------------------------------------------------------------------------
# sample: rng resolution (RandomGenerator | int | None)
# ---------------------------------------------------------------------------


def test_sample_with_int_seed_matches_random_generator_with_that_seed() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())

    assert np.array_equal(distribution.sample(7, 3), distribution.sample(7, RandomGenerator(3)))


def test_sample_without_rng_uses_the_reseedable_default_generator() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())
    try:
        set_seed(21)
        first = distribution.sample(5)
        set_seed(21)
        second = distribution.sample(5)
    finally:
        set_seed(42)

    assert np.array_equal(first, second)


def test_sample_positional_generator_is_used_as_is() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())
    rng = RandomGenerator(8)
    first = distribution.sample(4, rng)
    rng.reset()

    assert np.array_equal(distribution.sample(4, rng), first)


def test_sample_rejects_invalid_rng_type() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())

    with pytest.raises(TypeError):
        distribution.sample(3, "seed")  # type: ignore[arg-type]


def test_sample_rejects_negative_count() -> None:
    distribution = KDEDistribution(_samples_2d(), _kernel_2d())

    with pytest.raises(ValueError):
        distribution.sample(-1, RandomGenerator(0))
