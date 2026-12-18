from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.LocalityContext import LocalityContext
from fgx.mathing.localiting import Locality, UniformLocality
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CategoricalKernel,
    CyclicKernel,
    EpanechnikovKernel,
    GaussianKernel,
    NormalizedGaussianKernel,
    TriangularKernel,
    UniformKernel,
)
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality


class ConstantLocality(Locality):
    def __init__(self, value: float) -> None:
        self._value = value

    def locality(self, point1: np.ndarray, point2: np.ndarray) -> float:
        return self._value

    def max_locality(self) -> float:
        return self._value

    def min_locality(self) -> float:
        return self._value


class FirstArgumentLocality(Locality):
    """Asymmetric locality: the first coordinate of the first argument."""

    def locality(self, point1: np.ndarray, point2: np.ndarray) -> float:
        return float(np.asarray(point1).reshape(-1)[0])

    def max_locality(self) -> float:
        return 1.0


def _context(
    dataset: pd.DataFrame,
    configurations: list[NumericalFeatureConfiguration | CategoricalFeatureConfiguration],
) -> ConfigurationContext:
    return ConfigurationContext(
        RegressionBaseConfiguration(model=lambda X: np.zeros(len(X)), dataset=dataset),
        configurations,
    )


def _configuration_context() -> ConfigurationContext:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 5.0]})
    return _context(dataset, [NumericalFeatureConfiguration("x", np.array([0.0, 1.0]))])


def _rng_dataset(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "a": rng.normal(0.0, 1.0, n),
            "b": rng.uniform(-2.0, 2.0, n),
            "c": rng.normal(5.0, 3.0, n),
        }
    )


def _paper_widths(data: np.ndarray) -> np.ndarray:
    n, d = data.shape
    return (4.0 / ((d + 2.0) * n)) ** (1.0 / (d + 4.0)) * np.std(data, axis=0, ddof=1)


# ---------------------------------------------------------------------------
# construction and built-in localities
# ---------------------------------------------------------------------------


def test_builtin_localities_are_registered_on_construction() -> None:
    locality_context = LocalityContext(_configuration_context())

    assert locality_context.registry.contains("marginal")
    assert locality_context.registry.contains("kernel")
    assert locality_context.registry.contains("uniform")


def test_builtin_kernel_is_paper_silverman_normalized_gaussian_over_one_feature() -> None:
    dataset = _rng_dataset()
    context = LocalityContext(_context(dataset, [NumericalFeatureConfiguration("a", [0.0])]))

    kernel = context.registry.get("kernel")

    assert type(kernel) is NormalizedGaussianKernel
    np.testing.assert_allclose(
        kernel.bandwidth.widths, _paper_widths(dataset[["a"]].to_numpy()), rtol=1e-12
    )


def test_builtin_kernel_uses_the_joint_silverman_rule_for_two_features() -> None:
    dataset = _rng_dataset()
    configurations = [
        NumericalFeatureConfiguration("c", [0.0]),
        NumericalFeatureConfiguration("a", [0.0]),
    ]
    kernel = LocalityContext(_context(dataset, configurations)).registry.get("kernel")

    assert kernel.bandwidth.matrix.shape == (2, 2)
    np.testing.assert_allclose(
        kernel.bandwidth.widths, _paper_widths(dataset[["c", "a"]].to_numpy()), rtol=1e-12
    )


def test_builtin_kernel_ignores_constant_non_studied_columns() -> None:
    dataset = _rng_dataset()
    with_constant = dataset.assign(constant=7.0)

    plain = LocalityContext(_context(dataset, [NumericalFeatureConfiguration("a", [0.0])]))
    constant = LocalityContext(_context(with_constant, [NumericalFeatureConfiguration("a", [0.0])]))

    np.testing.assert_array_equal(
        plain.registry.get("kernel").bandwidth.matrix,
        constant.registry.get("kernel").bandwidth.matrix,
    )
    assert plain.registry.get("marginal").bin_limits[0].tolist() == (
        constant.registry.get("marginal").bin_limits[0].tolist()
    )


def test_builtin_kernel_repairs_a_constant_studied_feature_edge_case() -> None:
    dataset = _rng_dataset().assign(constant=7.0)
    configurations = [
        NumericalFeatureConfiguration("a", [0.0]),
        NumericalFeatureConfiguration("constant", [7.0]),
    ]

    context = LocalityContext(_context(dataset, configurations))
    kernel = context.registry.get("kernel")
    marginal = context.registry.get("marginal")

    expected_a = _paper_widths(dataset[["a", "b"]].to_numpy())[0]
    assert kernel.bandwidth.widths[0] == pytest.approx(expected_a)
    assert kernel.bandwidth.widths[1] == 1.0
    np.testing.assert_allclose(marginal.bin_limits[1], [6.5, 7.5])
    assert marginal.bin_limits[0].size > 2


def test_builtin_kernel_wraps_cyclic_features() -> None:
    dataset = pd.DataFrame({"month": np.arange(1.0, 13.0), "temp": np.linspace(0.0, 1.0, 12)})
    configurations = [
        NumericalFeatureConfiguration("month", np.arange(1.0, 13.0), period=12),
        NumericalFeatureConfiguration("temp", [0.5]),
    ]

    kernel = LocalityContext(_context(dataset, configurations)).registry.get("kernel")

    assert isinstance(kernel, CyclicKernel)
    assert kernel.periods == (12.0, None)


def test_builtin_kernel_applies_aitchison_aitken_to_categorical_features() -> None:
    dataset = pd.DataFrame({"island": ["A", "B", "C", "A"], "x": [0.0, 1.0, 2.0, 3.0]})
    configurations = [
        NumericalFeatureConfiguration("x", [1.0]),
        CategoricalFeatureConfiguration.from_default(dataset, "island", smoothing=0.25),
    ]

    kernel = LocalityContext(_context(dataset, configurations)).registry.get("kernel")

    assert isinstance(kernel, CategoricalKernel)
    assert kernel.levels == (None, 3)
    assert kernel.lambdas == (None, 0.25)


def test_builtin_marginal_bins_studied_features_with_one_bin_per_category() -> None:
    dataset = _rng_dataset().assign(island=np.tile(["A", "B", "C"], 20))
    configurations = [
        NumericalFeatureConfiguration("b", [0.0]),
        CategoricalFeatureConfiguration.from_default(dataset, "island"),
    ]

    marginal = LocalityContext(_context(dataset, configurations)).registry.get("marginal")

    assert isinstance(marginal, MarginalLocality)
    expected = BinLimits.from_silverman_bins(dataset[["b"]].to_numpy()).limits[0]
    np.testing.assert_allclose(marginal.bin_limits[0], expected)
    np.testing.assert_allclose(marginal.bin_limits[1], [-0.5, 0.5, 1.5, 2.5])


def test_builtin_localities_without_studied_features_are_uniform_edge_case() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0]})

    context = LocalityContext(_context(dataset, []))

    assert isinstance(context.registry.get("kernel"), UniformLocality)
    assert isinstance(context.registry.get("marginal"), UniformLocality)
    np.testing.assert_array_equal(context.diagonal_weights("kernel")._values, [1.0, 1.0])


def test_single_reference_row_uses_unit_widths_and_bins_edge_case() -> None:
    dataset = pd.DataFrame({"x": [2.0], "z": [1.0]})

    context = LocalityContext(_context(dataset, [NumericalFeatureConfiguration("x", [1.0, 2.0])]))

    assert context.registry.get("kernel").bandwidth.widths.tolist() == [1.0]
    assert context.registry.get("marginal").bin_limits[0].tolist() == [1.5, 2.5]


def test_construction_rejects_missing_values_in_a_studied_feature() -> None:
    dataset = pd.DataFrame({"x": [0.0, np.nan], "z": [1.0, 2.0]})

    with pytest.raises(ValueError, match="'x'"):
        LocalityContext(_context(dataset, [NumericalFeatureConfiguration("x", [0.0])]))


def test_construction_rejects_missing_values_in_a_studied_category() -> None:
    dataset = pd.DataFrame({"c": ["A", None], "z": [1.0, 2.0]})
    configuration = CategoricalFeatureConfiguration("c", np.array(["A"]))

    with pytest.raises(ValueError, match="'c'"):
        LocalityContext(_context(dataset, [configuration]))


def test_construction_ignores_missing_values_in_non_studied_columns() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "z": [np.nan, "text"]})

    context = LocalityContext(_context(dataset, [NumericalFeatureConfiguration("x", [0.0])]))

    assert context.reference_points().shape == (2, 1)


# ---------------------------------------------------------------------------
# register
# ---------------------------------------------------------------------------


def test_register_adds_a_named_locality() -> None:
    context = LocalityContext(_configuration_context())
    locality = ConstantLocality(0.5)

    context.register("constant", locality)

    assert context.registry.get("constant") is locality


def test_register_rejects_a_duplicated_name() -> None:
    context = LocalityContext(_configuration_context())

    with pytest.raises(KeyError):
        context.register("kernel", ConstantLocality(0.5))


def test_register_rejects_non_localities() -> None:
    context = LocalityContext(_configuration_context())

    with pytest.raises(TypeError):
        context.register("bad", "not a locality")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# reference_points and grid_points
# ---------------------------------------------------------------------------


def test_reference_points_are_the_studied_columns_in_configured_order() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "y": [5.0, 6.0], "s": ["a", "b"]})
    configurations = [
        NumericalFeatureConfiguration("y", [0.0]),
        NumericalFeatureConfiguration("x", [0.0]),
    ]

    points = LocalityContext(_context(dataset, configurations)).reference_points()

    np.testing.assert_array_equal(points, [[5.0, 0.0], [6.0, 1.0]])


def test_reference_points_encode_categories_and_are_read_only() -> None:
    dataset = pd.DataFrame({"c": ["b", "z", "a"]})
    configuration = CategoricalFeatureConfiguration("c", np.array(["a", "b"]))

    points = LocalityContext(_context(dataset, [configuration])).reference_points()

    np.testing.assert_array_equal(points, [[1.0], [-1.0], [0.0]])
    with pytest.raises(ValueError):
        points[0, 0] = 3.0


def test_reference_points_without_studied_features_have_no_columns_edge_case() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0]})

    assert LocalityContext(_context(dataset, [])).reference_points().shape == (3, 0)


def test_reference_points_reject_non_numeric_numerical_features() -> None:
    dataset = pd.DataFrame({"x": ["a", "b"]})

    with pytest.raises(ValueError, match="numeric"):
        LocalityContext(_context(dataset, [NumericalFeatureConfiguration("x", [0.0])]))


def test_grid_points_form_the_product_of_studied_values() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "c": ["u", "v"]})
    configurations = [
        NumericalFeatureConfiguration("x", [0.0, 0.5, 1.0]),
        CategoricalFeatureConfiguration("c", np.array(["u", "v"])),
    ]

    points = LocalityContext(_context(dataset, configurations)).grid_points()

    assert points.shape == (3, 2, 2)
    np.testing.assert_array_equal(points[1, 1], [0.5, 1.0])
    np.testing.assert_array_equal(points[2, 0], [1.0, 0.0])


def test_grid_points_single_feature_and_read_only() -> None:
    points = LocalityContext(_configuration_context()).grid_points()

    np.testing.assert_array_equal(points, [[0.0], [1.0]])
    with pytest.raises(ValueError):
        points[0, 0] = 1.0


def test_grid_points_without_studied_features_are_empty_edge_case() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0]})

    assert LocalityContext(_context(dataset, [])).grid_points().shape == (0,)


def test_grid_points_reject_unencodable_values() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0]})

    class TextConfiguration(NumericalFeatureConfiguration):
        def encode(self, values: object) -> np.ndarray:  # type: ignore[override]
            raise ValueError("cannot encode")

    with pytest.raises(ValueError, match="cannot encode"):
        LocalityContext(_context(dataset, [TextConfiguration("x", [0.0])]))


# ---------------------------------------------------------------------------
# diagonal_weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["uniform", "marginal", "kernel"])
def test_diagonal_weights_match_pairwise_localities_on_studied_features(name: str) -> None:
    dataset = _rng_dataset(25).assign(label="text")
    configurations = [NumericalFeatureConfiguration.from_default(dataset, "b", n_points=40)]
    context = LocalityContext(_context(dataset, configurations))
    locality = context.registry.get(name)
    grid_points = context.grid_points().reshape(-1, 1)
    reference = context.reference_points()
    expected = np.array(
        [[locality.locality(row, point) for row in reference] for point in grid_points]
    )

    weights = context.diagonal_weights(name)

    np.testing.assert_allclose(weights._values, expected, rtol=1e-12, atol=0.0)


def test_diagonal_weights_two_feature_kernel_matches_pairwise_loop() -> None:
    dataset = _rng_dataset(30)
    configurations = [
        NumericalFeatureConfiguration("a", np.linspace(-1.0, 1.0, 4)),
        NumericalFeatureConfiguration("c", np.linspace(0.0, 9.0, 3)),
    ]
    context = LocalityContext(_context(dataset, configurations))
    kernel = context.registry.get("kernel")
    points = context.grid_points()
    reference = context.reference_points()

    weights = context.diagonal_weights("kernel")._values

    assert weights.shape == (4, 3, 30)
    for i in range(4):
        for j in range(3):
            expected = [kernel.locality(row, points[i, j]) for row in reference]
            np.testing.assert_allclose(weights[i, j], expected, rtol=1e-12)


def test_diagonal_weights_with_more_grid_points_than_instances() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 3.0]})
    context = LocalityContext(
        _context(dataset, [NumericalFeatureConfiguration("x", np.linspace(0.0, 3.0, 50))])
    )
    kernel = context.registry.get("kernel")

    weights = context.diagonal_weights("kernel")._values

    expected = np.array(
        [
            [kernel.locality(row, point) for row in context.reference_points()]
            for point in context.grid_points()
        ]
    )
    np.testing.assert_allclose(weights, expected, rtol=1e-12)


def test_diagonal_weights_keep_instance_first_order_for_custom_localities() -> None:
    dataset = pd.DataFrame({"x": [10.0, 20.0, 30.0]})
    context = LocalityContext(
        _context(dataset, [NumericalFeatureConfiguration("x", np.array([1.0, 2.0]))])
    )
    context.register("first", FirstArgumentLocality())

    weights = context.diagonal_weights("first")._values

    np.testing.assert_array_equal(weights, [[10.0, 20.0, 30.0], [10.0, 20.0, 30.0]])


def test_diagonal_weights_binds_to_provided_grid() -> None:
    configuration_context = _configuration_context()
    locality_context = LocalityContext(configuration_context)
    grid = configuration_context.get_grid()

    result = locality_context.diagonal_weights("uniform", grid)

    assert result.grid() is grid


def test_diagonal_weights_rejects_a_locality_over_every_dataset_column() -> None:
    context = LocalityContext(_configuration_context())
    context.register("full", GaussianKernel(Bandwidth.from_diagonal(np.ones(2))))

    with pytest.raises(ValueError, match="studied feature"):
        context.diagonal_weights("full")


def test_diagonal_weights_rejects_a_marginal_locality_of_wrong_dimension() -> None:
    context = LocalityContext(_configuration_context())
    context.register("bins", MarginalLocality([np.array([0.0, 1.0])] * 3))

    with pytest.raises(ValueError, match="3 dimension"):
        context.diagonal_weights("bins")


def test_diagonal_weights_rejects_a_grid_of_another_shape() -> None:
    from fgx.mathing.dataholding import Grid

    context = LocalityContext(_configuration_context())
    grid = Grid({"x": np.array([0.0]), "dataset_index": np.arange(3)})

    with pytest.raises(ValueError, match="grid shape"):
        context.diagonal_weights("uniform", grid)


def test_diagonal_weights_rejects_unknown_names() -> None:
    with pytest.raises(KeyError):
        LocalityContext(_configuration_context()).diagonal_weights("missing")


def test_marginal_diagonal_weights_are_binary() -> None:
    # The weight must be pure studied-feature bin membership (0 or 1).
    dataset = pd.DataFrame({"x": np.linspace(0.0, 10.0, 12), "y": np.linspace(0.0, 5.0, 12)})
    configuration = _context(
        dataset, [NumericalFeatureConfiguration("x", np.linspace(0.0, 10.0, 20))]
    )
    values = np.asarray(LocalityContext(configuration).diagonal_weights("marginal")._values)
    assert set(np.unique(values).tolist()) <= {0.0, 1.0}
    assert values.min() == 0.0 and values.max() == 1.0


# ---------------------------------------------------------------------------
# weights (full virtual rows, validation path)
# ---------------------------------------------------------------------------


def test_weights_match_a_loop_over_full_virtual_rows() -> None:
    configuration_context = _configuration_context()
    context = LocalityContext(configuration_context)
    kernel = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 4.0])))
    context.register("full", kernel)
    point = np.array([0.5, 2.0])
    virtual = configuration_context.virtual_dataframe().to_numpy(dtype=float)
    expected = np.array([kernel.locality(point, row) for row in virtual]).reshape(2, 3)

    weights = context.weights("full", point)

    np.testing.assert_allclose(weights._values, expected, rtol=1e-12)


def test_weights_shape_matches_virtual_grid_shape_and_are_cached() -> None:
    configuration_context = _configuration_context()
    locality_context = LocalityContext(configuration_context)

    weights = locality_context.weights("uniform", np.array([0.0, 1.0]))

    assert weights.shape() == configuration_context.get_grid().shape()
    assert locality_context.weights("uniform", np.array([0.0, 1.0])) is weights


def test_weights_cache_follows_re_registered_localities_edge_case() -> None:
    context = LocalityContext(_configuration_context())
    context.register("constant", ConstantLocality(0.25))
    first = context.weights("constant", np.array([0.0, 1.0]))

    context.registry.remove("constant")
    context.register("constant", ConstantLocality(0.75))
    second = context.weights("constant", np.array([0.0, 1.0]))

    assert first[0, 0] == 0.25
    assert second[0, 0] == 0.75


def test_weights_reject_non_numeric_datasets() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "s": ["a", "b"]})
    context = LocalityContext(_context(dataset, [NumericalFeatureConfiguration("x", [0.0])]))

    with pytest.raises(ValueError, match="all-numeric"):
        context.weights("uniform", np.array([0.0, 0.0]))


# ---------------------------------------------------------------------------
# kernel options of the built-in "kernel" locality
# ---------------------------------------------------------------------------

_KERNEL_TYPES = {
    "gaussian": NormalizedGaussianKernel,
    "epanechnikov": EpanechnikovKernel,
    "triangular": TriangularKernel,
    "uniform": UniformKernel,
}


@pytest.mark.parametrize("name", ["gaussian", "epanechnikov", "triangular", "uniform"])
def test_builtin_kernel_uses_the_configured_base_kernel(name: str) -> None:
    dataset = _rng_dataset()
    configuration = NumericalFeatureConfiguration("a", [0.0], kernel=name)

    kernel = LocalityContext(_context(dataset, [configuration])).registry.get("kernel")

    assert type(kernel) is _KERNEL_TYPES[name]
    np.testing.assert_allclose(
        kernel.bandwidth.widths, _paper_widths(dataset[["a"]].to_numpy()), rtol=1e-12
    )


def test_builtin_kernel_multiplies_each_silverman_width_by_its_factor() -> None:
    dataset = _rng_dataset()
    configurations = [
        NumericalFeatureConfiguration("a", [0.0], bandwidth_factor=2.0),
        NumericalFeatureConfiguration("b", [0.0], bandwidth_factor=0.5),
    ]

    kernel = LocalityContext(_context(dataset, configurations)).registry.get("kernel")

    expected = _paper_widths(dataset[["a", "b"]].to_numpy()) * np.array([2.0, 0.5])
    np.testing.assert_allclose(kernel.bandwidth.widths, expected, rtol=1e-12)
    np.testing.assert_allclose(np.diag(kernel.bandwidth.matrix), expected**2, rtol=1e-12)


@pytest.mark.parametrize("name", ["gaussian", "epanechnikov", "triangular", "uniform"])
def test_builtin_kernel_wraps_every_base_kernel_for_cyclic_and_categorical_features(
    name: str,
) -> None:
    dataset = pd.DataFrame(
        {
            "month": np.tile(np.arange(1.0, 13.0), 3),
            "island": np.tile(["A", "B", "C"], 12),
        }
    )
    month = NumericalFeatureConfiguration("month", [1.0, 12.0], period=12, kernel=name)
    island = CategoricalFeatureConfiguration.from_default(dataset, "island", smoothing=0.2)
    numerical_only = NumericalFeatureConfiguration("month", [1.0, 12.0], period=12, kernel=name)

    context = LocalityContext(_context(dataset, [month, island]))
    kernel = context.registry.get("kernel")
    cyclic_only = LocalityContext(_context(dataset, [numerical_only])).registry.get("kernel")

    assert isinstance(kernel, CategoricalKernel)
    assert isinstance(kernel.kernel, CyclicKernel)
    assert type(kernel.kernel.kernel) is _KERNEL_TYPES[name]
    # The categorical dimension is neutral: the weight is the one-feature cyclic
    # kernel times the Aitchison-Aitken factor (paper Eq. (10)).
    codes = island.encode(dataset["island"])
    for point in ([1.0, 0.0], [12.0, 2.0]):
        factors = np.where(codes == point[1], 0.8, 0.1)
        expected = cyclic_only.localities(np.array(point[:1]), dataset[["month"]].to_numpy())
        weights = kernel.localities(np.array(point), np.column_stack([dataset["month"], codes]))
        np.testing.assert_allclose(weights, expected * factors, rtol=1e-12)


def test_builtin_kernel_options_ignore_constant_feature_repair_edge_case() -> None:
    dataset = _rng_dataset().assign(constant=7.0)
    configuration = NumericalFeatureConfiguration(
        "constant", [7.0], kernel="uniform", bandwidth_factor=3.0
    )

    kernel = LocalityContext(_context(dataset, [configuration])).registry.get("kernel")

    assert type(kernel) is UniformKernel
    assert kernel.bandwidth.widths.tolist() == [3.0]


def test_builtin_kernel_rejects_numerical_features_with_different_kernels() -> None:
    configurations = [
        NumericalFeatureConfiguration("a", [0.0], kernel="gaussian"),
        NumericalFeatureConfiguration("b", [0.0], kernel="uniform"),
    ]

    with pytest.raises(ValueError, match="share one base kernel"):
        LocalityContext(_context(_rng_dataset(), configurations))
