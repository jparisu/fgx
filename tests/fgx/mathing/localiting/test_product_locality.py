from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.localiting import Locality, ProductLocality, UniformLocality
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CategoricalKernel,
    EpanechnikovKernel,
    NormalizedGaussianKernel,
)
from fgx.mathing.localiting.marginalizing import MarginalLocality


class FirstComponentLocality(Locality):
    """A locality of any dimension: the first component of the first point."""

    def locality(self, point1: np.ndarray, point2: np.ndarray) -> float:
        return float(np.asarray(point1).reshape(-1)[0])

    def max_locality(self) -> float:
        return 1.0


def _gaussian(width: float) -> NormalizedGaussianKernel:
    return NormalizedGaussianKernel(Bandwidth.from_widths(np.array([width])))


# ---------------------------------------------------------------------------
# construction and dimension
# ---------------------------------------------------------------------------


def test_dimensions_are_read_from_the_factors() -> None:
    product = ProductLocality([_gaussian(1.0), MarginalLocality([np.array([0.0, 1.0])] * 2)])

    assert product.dimensions == (1, 2)
    assert product.dimension == 3
    assert len(product.factors) == 2


def test_explicit_dimensions_size_a_factor_of_any_dimension() -> None:
    product = ProductLocality([UniformLocality(0.5), _gaussian(1.0)], dimensions=[2, 1])

    assert product.dimensions == (2, 1)
    assert product.dimension == 3


def test_a_single_factor_is_its_own_product_edge_case() -> None:
    kernel = _gaussian(0.7)
    product = ProductLocality([kernel])

    point, references = np.array([0.2]), np.array([[0.0], [0.5], [3.0]])
    np.testing.assert_allclose(
        product.localities(point, references), kernel.localities(point, references)
    )


@pytest.mark.parametrize(
    ("factors", "dimensions", "error", "match"),
    [
        ([], None, ValueError, "empty"),
        (["not a locality"], None, TypeError, "Locality"),
        ([UniformLocality()], None, ValueError, "give dimensions"),
        ([_gaussian(1.0)], [1, 1], ValueError, "one size per factor"),
        ([_gaussian(1.0)], [2], ValueError, "defined over 1"),
        ([UniformLocality()], [0], ValueError, "positive"),
        ([UniformLocality()], [1.5], TypeError, "integer"),
        ([UniformLocality()], [True], TypeError, "integer"),
    ],
)
def test_construction_rejects_invalid_factors_or_sizes(
    factors: list[object], dimensions: list[object] | None, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        ProductLocality(factors, dimensions)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# locality and localities
# ---------------------------------------------------------------------------


def test_locality_is_the_product_of_the_factors_on_their_blocks() -> None:
    first, second = _gaussian(1.0), EpanechnikovKernel(Bandwidth.from_widths(np.array([2.0])))
    product = ProductLocality([first, second])

    value = product.locality(np.array([0.0, 0.0]), np.array([0.5, 1.0]))

    expected = first.locality(np.array([0.0]), np.array([0.5])) * second.locality(
        np.array([0.0]), np.array([1.0])
    )
    assert value == pytest.approx(expected)


def test_diagonal_gaussian_product_equals_the_joint_normalized_gaussian() -> None:
    widths = np.array([0.5, 2.0])
    product = ProductLocality([_gaussian(widths[0]), _gaussian(widths[1])])
    joint = NormalizedGaussianKernel(Bandwidth.from_widths(widths))
    references = np.random.default_rng(0).normal(size=(20, 2))

    np.testing.assert_allclose(
        product.localities(np.array([0.1, -0.3]), references),
        joint.localities(np.array([0.1, -0.3]), references),
        rtol=1e-12,
    )


def test_localities_match_the_pairwise_loop_with_a_categorical_factor() -> None:
    categorical = CategoricalKernel(
        NormalizedGaussianKernel(Bandwidth.from_value(1.0 / (2.0 * np.pi))),
        levels=[3],
        lambdas=[0.3],
    )
    product = ProductLocality([_gaussian(1.0), categorical])
    point = np.array([0.0, 1.0])
    references = np.array([[0.0, 1.0], [1.0, 2.0], [-0.5, 0.0]])

    values = product.localities(point, references)

    expected = [product.locality(point, row) for row in references]
    np.testing.assert_allclose(values, expected, rtol=1e-12)
    assert values[0] / values[1] == pytest.approx(
        _gaussian(1.0).locality([0.0], [0.0]) * 0.7 / (_gaussian(1.0).locality([0.0], [1.0]) * 0.15)
    )


def test_localities_keep_the_argument_order_of_each_factor() -> None:
    product = ProductLocality([FirstComponentLocality(), _gaussian(1.0)], dimensions=[1, 1])

    values = product.localities(np.array([0.5, 0.0]), np.array([[9.0, 0.0], [3.0, 0.0]]))

    np.testing.assert_allclose(values, 0.5 * _gaussian(1.0).locality([0.0], [0.0]))


def test_locality_rejects_points_of_another_size() -> None:
    product = ProductLocality([_gaussian(1.0), _gaussian(1.0)])

    with pytest.raises(ValueError, match="2 components"):
        product.locality(np.array([0.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="same shape"):
        product.locality(np.array([0.0, 0.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="2 components"):
        product.localities(np.array([0.0, 0.0, 0.0]), np.zeros((2, 3)))


# ---------------------------------------------------------------------------
# bounds
# ---------------------------------------------------------------------------


def test_max_and_min_are_the_products_of_the_factor_bounds() -> None:
    first, second = _gaussian(1.0), UniformLocality(0.5)
    product = ProductLocality([first, second], dimensions=[1, 1])

    assert product.max_locality() == pytest.approx(first.max_locality() * 0.5)
    assert product.min_locality() == pytest.approx(0.0)


def test_bounds_of_constant_factors_are_constant_edge_case() -> None:
    product = ProductLocality([UniformLocality(0.5), UniformLocality(0.4)], dimensions=[1, 2])

    assert product.max_locality() == pytest.approx(0.2)
    assert product.min_locality() == pytest.approx(0.2)
    assert product.locality(np.zeros(3), np.ones(3)) == pytest.approx(0.2)
