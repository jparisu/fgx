from __future__ import annotations

import numpy as np

from fgx.mathing.localiting import (
    DeltaLocality,
    Locality,
    UniformLocality,
    silverman_bandwidth,
)
from fgx.mathing.localiting.kerneling import Bandwidth


def test_public_symbols_are_importable_from_localiting() -> None:
    assert Locality.__name__ == "Locality"
    assert UniformLocality.__name__ == "UniformLocality"
    assert DeltaLocality.__name__ == "DeltaLocality"
    assert silverman_bandwidth.__name__ == "silverman_bandwidth"


def test_concrete_localities_work_through_public_module_api() -> None:
    uniform = UniformLocality(0.2)
    delta = DeltaLocality(0.25)
    point1 = np.array([0.0, 0.0])
    point2 = np.array([0.1, 0.1])
    point3 = np.array([1.0, 1.0])

    assert uniform(point1, point3) == 0.2
    assert uniform.max_locality() == 0.2
    assert uniform.min_locality() == 0.2
    assert delta(point1, point2) == 1.0
    assert delta(point1, point3) == 0.0
    assert delta.max_locality() == 1.0
    assert delta.min_locality() == 0.0


def test_silverman_bandwidth_aligns_with_bandwidth_public_workflow() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [1.0, 2.0],
            [2.0, 4.0],
            [3.0, 8.0],
        ]
    )

    per_dimension = silverman_bandwidth(data)
    bandwidth = Bandwidth.from_silverman(data)

    # The Bandwidth matrix stores variances (squared Silverman bandwidths) under the
    # covariance convention, so the effective bandwidth is its square root.
    assert np.allclose(per_dimension, np.sqrt(np.diag(bandwidth.matrix)))


def test_constant_column_keeps_the_kernel_weights_of_the_other_columns() -> None:
    """Regression: one constant column must not change the l-PDP weights of the rest."""
    from fgx.mathing.localiting.kerneling import GaussianKernel

    rng = np.random.default_rng(3)
    studied = rng.normal(size=(200, 2))
    with_constant = np.column_stack([studied, np.full(200, 4.0)])

    full = GaussianKernel(Bandwidth.from_silverman(with_constant, dimensions=2))
    reference = GaussianKernel(Bandwidth.from_silverman(studied))
    point = np.array([0.3, -0.2])

    full_weights = full.localities(np.append(point, 4.0), with_constant)
    reference_weights = reference.localities(point, studied)

    # The constant column contributes a zero difference, so the weights only
    # differ by the constant 1 / h_constant factor (h_constant = 1.0 here).
    assert np.allclose(full.bandwidth.widths[:2], reference.bandwidth.widths)
    assert np.allclose(full_weights, reference_weights)


def test_vectorized_localities_match_pairwise_calls_through_public_api() -> None:
    references = np.random.default_rng(4).normal(size=(30, 2))
    point = np.array([0.1, 0.2])

    for locality in (UniformLocality(0.4), DeltaLocality(0.8)):
        expected = [locality(point, row) for row in references]
        assert np.array_equal(locality.localities(point, references), expected)
