from __future__ import annotations

import numpy as np

from fgx.mathing.distributing import Distribution
from fgx.mathing.distributing.parametrizing import (
    ExponentialDistribution,
    GaussianDistribution,
    UniformDistribution,
)
from fgx.mathing.randoming import RandomGenerator


def test_public_modules_expose_distribution_and_parametric_classes() -> None:
    assert Distribution.__name__ == "Distribution"
    assert GaussianDistribution.__name__ == "GaussianDistribution"
    assert UniformDistribution.__name__ == "UniformDistribution"
    assert ExponentialDistribution.__name__ == "ExponentialDistribution"


def test_gaussian_workflow_from_samples_to_sampling_is_reproducible() -> None:
    fitted = GaussianDistribution.from_samples(np.array([1.0, 3.0, 5.0, 7.0]))

    pdfs = fitted.pdfs(np.array([2.0, 4.0, 6.0]))
    samples1 = fitted.sample(4, RandomGenerator(seed=21))
    samples2 = fitted.sample(4, RandomGenerator(seed=21))

    assert pdfs.shape == (3,)
    assert samples1.shape == (4, 1)
    assert np.allclose(samples1, samples2)


def test_uniform_workflow_from_samples_to_distribution_queries() -> None:
    fitted = UniformDistribution.from_samples(np.array([2.0, 4.0, 6.0, 8.0]))

    assert np.allclose(fitted.percentiles([0.0, 0.5, 1.0]), np.array([2.0, 5.0, 8.0]))
    assert np.allclose(fitted.cdfs(np.array([1.0, 5.0, 9.0])), np.array([0.0, 0.5, 1.0]))


def test_exponential_workflow_from_samples_to_distribution_queries() -> None:
    fitted = ExponentialDistribution.from_samples(np.array([0.25, 0.5, 0.75, 0.5]))

    assert fitted.max_pdf() == fitted.pdf(np.array([0.0]))
    assert fitted.cdfs(np.array([-1.0, 0.0, 1.0])).shape == (3,)


def test_sampling_delegates_to_random_generator_distribution_methods(monkeypatch) -> None:
    rng = RandomGenerator(seed=0)
    called: list[tuple[str, float, float, int] | tuple[str, float, int]] = []

    def gaussian(mean: float, stddev: float, n: int = 1) -> np.ndarray:
        called.append(("gaussian", mean, stddev, n))
        return np.full(n, mean)

    def uniform(a: float, b: float, n: int = 1) -> np.ndarray:
        called.append(("uniform", a, b, n))
        return np.full(n, a)

    def exponential(rate: float, n: int = 1) -> np.ndarray:
        called.append(("exponential", rate, n))
        return np.full(n, 1.0 / rate)

    monkeypatch.setattr(rng, "gaussian", gaussian)
    monkeypatch.setattr(rng, "uniform", uniform)
    monkeypatch.setattr(rng, "exponential", exponential)

    gaussian_samples = GaussianDistribution(mean=2.0, variance=9.0).sample(3, rng)
    uniform_samples = UniformDistribution(lower=1.0, upper=5.0).sample(2, rng)
    exponential_samples = ExponentialDistribution(rate=4.0).sample(2, rng)

    assert gaussian_samples.shape == (3, 1)
    assert uniform_samples.shape == (2, 1)
    assert exponential_samples.shape == (2, 1)
    assert ("gaussian", 2.0, 3.0, 3) in called
    assert ("uniform", 1.0, 5.0, 2) in called
    assert ("exponential", 4.0, 2) in called
