from __future__ import annotations

import numpy as np

from fgx.mathing.distributing.sampling import (
    HistogramDistribution,
    KDEDistribution,
    WeightedHistogramDistribution,
    WeightedKDEDistribution,
)
from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel
from fgx.mathing.localiting.marginalizing import MarginalLocality
from fgx.mathing.randoming import RandomGenerator


def test_public_sampling_module_exposes_empirical_distribution_classes() -> None:
    assert HistogramDistribution.__name__ == "HistogramDistribution"
    assert KDEDistribution.__name__ == "KDEDistribution"
    assert WeightedHistogramDistribution.__name__ == "WeightedHistogramDistribution"
    assert WeightedKDEDistribution.__name__ == "WeightedKDEDistribution"


def test_histogram_workflow_supports_queries_and_reproducible_resampling() -> None:
    distribution = HistogramDistribution(
        samples=np.array([0.1, 0.2, 0.9]),
        locality=MarginalLocality(bin_limits=[np.array([0.0, 0.5, 1.0])]),
    )

    pdfs = distribution.pdfs(np.array([0.15, 0.75]))
    sample1 = distribution.sample(4, RandomGenerator(seed=17))
    sample2 = distribution.sample(4, RandomGenerator(seed=17))

    assert pdfs.shape == (2,)
    assert sample1.shape == (4, 1)
    assert np.allclose(sample1, sample2)


def test_kde_workflow_supports_queries_and_reproducible_resampling() -> None:
    distribution = KDEDistribution(
        samples=np.array([0.0, 1.0, 2.0]),
        kernel=GaussianKernel(Bandwidth.from_value(1.0)),
    )

    cdfs = distribution.cdfs(np.array([0.5, 1.0, 3.0]))
    sample1 = distribution.sample(4, RandomGenerator(seed=18))
    sample2 = distribution.sample(4, RandomGenerator(seed=18))

    assert cdfs.shape == (3,)
    assert sample1.shape == (4, 1)
    assert np.allclose(sample1, sample2)


def test_weighted_workflows_expose_weight_information_and_weighted_queries() -> None:
    locality = MarginalLocality(bin_limits=[np.array([0.0, 0.5, 1.0])])
    kernel = GaussianKernel(Bandwidth.from_value(1.0))
    samples = np.array([0.0, 0.25, 0.75])
    weights = np.array([1.0, 3.0, 1.0])

    weighted_histogram = WeightedHistogramDistribution(samples, locality, weights)
    weighted_kde = WeightedKDEDistribution(samples, kernel, weights)

    assert weighted_histogram.max_weight() == 3.0
    assert weighted_kde.max_weight() == 3.0
    assert weighted_histogram.pdf(np.array([0.25])) > weighted_histogram.pdf(np.array([0.75]))
    assert weighted_kde.pdf(np.array([0.25])) == weighted_kde.max_pdf()
