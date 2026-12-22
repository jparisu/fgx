from __future__ import annotations

from math import pi

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.configuring.localiting import LocalityConfiguration
from fgx.mathing.localiting import Locality, ProductLocality, UniformLocality
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CategoricalKernel,
    CyclicKernel,
    EpanechnikovKernel,
    GaussianKernel,
    Kernel,
    NormalizedGaussianKernel,
    TriangularKernel,
    UniformKernel,
)
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality


class ExponentialKernel(Kernel):
    """A custom kernel: ``exp(-d)``."""

    def _apply(self, distance: float) -> float:
        return float(np.exp(-distance))

    def _max_locality(self) -> float:
        return 1.0

    def _density_normalization(self, dimension: int) -> float:
        return 1.0


def _rng_dataset(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "a": rng.normal(0.0, 1.0, n),
            "b": rng.uniform(-2.0, 2.0, n),
            "c": rng.normal(5.0, 3.0, n),
        }
    )


def _numerical(*names: str) -> list[NumericalFeatureConfiguration]:
    return [NumericalFeatureConfiguration(name, [0.0]) for name in names]


def _paper_widths(data: np.ndarray) -> np.ndarray:
    n, d = data.shape
    return (4.0 / ((d + 2.0) * n)) ** (1.0 / (d + 4.0)) * np.std(data, axis=0, ddof=1)


def _island_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {"month": np.tile(np.arange(1.0, 13.0), 3), "island": np.tile(["A", "B", "C"], 12)}
    )


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def test_construction_stores_the_features_in_order_and_the_locality() -> None:
    locality = GaussianKernel(Bandwidth.from_diagonal(np.ones(2)))

    configuration = LocalityConfiguration(["b", "a"], locality)

    assert configuration.study_features == ("b", "a")
    assert configuration.locality is locality
    assert "GaussianKernel" in repr(configuration)


def test_construction_accepts_a_locality_of_any_dimension() -> None:
    configuration = LocalityConfiguration(("a", "b", "c"), UniformLocality(0.5))

    assert configuration.study_features == ("a", "b", "c")


def test_construction_without_features_edge_case() -> None:
    configuration = LocalityConfiguration([], UniformLocality())

    assert configuration.study_features == ()


@pytest.mark.parametrize(
    ("features", "locality", "error", "match"),
    [
        ("ab", UniformLocality(), TypeError, "not a string"),
        ([1], UniformLocality(), TypeError, "feature names"),
        ([""], UniformLocality(), ValueError, "empty"),
        (["a", "a"], UniformLocality(), ValueError, "repeats"),
        (["a"], "kernel", TypeError, "Locality"),
        (["a"], GaussianKernel(Bandwidth.from_diagonal(np.ones(2))), ValueError, "2 dimension"),
    ],
)
def test_construction_rejects_invalid_features_or_localities(
    features: object, locality: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        LocalityConfiguration(features, locality)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# from_uniform
# ---------------------------------------------------------------------------


def test_from_uniform_weighs_every_instance_one() -> None:
    configuration = LocalityConfiguration.from_uniform(_numerical("a", "b"))

    assert configuration.study_features == ("a", "b")
    assert isinstance(configuration.locality, UniformLocality)
    assert configuration.locality.value == 1.0


def test_from_uniform_accepts_categorical_features() -> None:
    island = CategoricalFeatureConfiguration("island", np.array(["A", "B"]))

    assert LocalityConfiguration.from_uniform([island]).study_features == ("island",)


def test_from_uniform_without_features_edge_case() -> None:
    assert LocalityConfiguration.from_uniform([]).study_features == ()


def test_from_uniform_rejects_feature_names() -> None:
    with pytest.raises(TypeError, match="FeatureConfiguration"):
        LocalityConfiguration.from_uniform(["a"])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# from_marginal
# ---------------------------------------------------------------------------


def test_from_marginal_bins_studied_features_with_one_bin_per_category() -> None:
    dataset = _rng_dataset().assign(island=np.tile(["A", "B", "C"], 20))
    features = [
        NumericalFeatureConfiguration("b", [0.0]),
        CategoricalFeatureConfiguration.from_default(dataset, "island"),
    ]

    marginal = LocalityConfiguration.from_marginal(dataset, features).locality

    assert isinstance(marginal, MarginalLocality)
    expected = BinLimits.from_silverman_bins(dataset[["b"]].to_numpy()).limits[0]
    np.testing.assert_allclose(marginal.bin_limits[0], expected)
    np.testing.assert_allclose(marginal.bin_limits[1], [-0.5, 0.5, 1.5, 2.5])


def test_from_marginal_gives_an_integer_feature_one_bin_per_integer() -> None:
    dataset = _rng_dataset().assign(month=np.tile(np.arange(1, 13), 5))

    marginal = LocalityConfiguration.from_marginal(dataset, _numerical("month")).locality

    assert isinstance(marginal, MarginalLocality)
    np.testing.assert_allclose(marginal.bin_limits[0], np.arange(0.5, 13.0, 1.0))


def test_from_marginal_ignores_constant_non_studied_columns() -> None:
    dataset = _rng_dataset()

    plain = LocalityConfiguration.from_marginal(dataset, _numerical("a")).locality
    constant = LocalityConfiguration.from_marginal(dataset.assign(k=7.0), _numerical("a")).locality

    assert plain.bin_limits[0].tolist() == constant.bin_limits[0].tolist()


def test_from_marginal_repairs_constant_features_and_single_rows_edge_case() -> None:
    dataset = _rng_dataset().assign(constant=7.0)

    marginal = LocalityConfiguration.from_marginal(dataset, _numerical("a", "constant")).locality
    single = LocalityConfiguration.from_marginal(pd.DataFrame({"x": [2.0]}), _numerical("x"))

    np.testing.assert_allclose(marginal.bin_limits[1], [6.5, 7.5])
    assert marginal.bin_limits[0].size > 2
    assert single.locality.bin_limits[0].tolist() == [1.5, 2.5]
    assert isinstance(LocalityConfiguration.from_marginal(dataset, []).locality, UniformLocality)


def test_from_marginal_rejects_missing_values_in_a_studied_feature() -> None:
    dataset = pd.DataFrame({"x": [0.0, np.nan]})

    with pytest.raises(ValueError, match="'x'"):
        LocalityConfiguration.from_marginal(dataset, _numerical("x"))


# ---------------------------------------------------------------------------
# from_kernel
# ---------------------------------------------------------------------------


def test_from_kernel_is_the_paper_silverman_normalized_gaussian_for_one_feature() -> None:
    dataset = _rng_dataset()

    kernel = LocalityConfiguration.from_kernel(dataset, _numerical("a")).locality

    assert type(kernel) is NormalizedGaussianKernel
    np.testing.assert_allclose(
        kernel.bandwidth.widths, _paper_widths(dataset[["a"]].to_numpy()), rtol=1e-12
    )


def test_from_kernel_multiplies_one_kernel_per_feature_with_the_joint_silverman_rule() -> None:
    dataset = _rng_dataset()

    configuration = LocalityConfiguration.from_kernel(dataset, _numerical("c", "a"))

    product = configuration.locality
    assert isinstance(product, ProductLocality)
    assert configuration.study_features == ("c", "a")
    widths = [factor.bandwidth.widths[0] for factor in product.factors]
    np.testing.assert_allclose(widths, _paper_widths(dataset[["c", "a"]].to_numpy()), rtol=1e-12)


def test_from_kernel_with_two_gaussians_is_the_diagonal_paper_kernel() -> None:
    dataset = _rng_dataset()
    points = dataset[["a", "b"]].to_numpy()

    product = LocalityConfiguration.from_kernel(dataset, _numerical("a", "b")).locality

    joint = NormalizedGaussianKernel(Bandwidth.from_widths(_paper_widths(points)))
    np.testing.assert_allclose(
        product.localities(np.array([0.2, -0.4]), points),
        joint.localities(np.array([0.2, -0.4]), points),
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "kernel_type", [NormalizedGaussianKernel, EpanechnikovKernel, TriangularKernel, UniformKernel]
)
def test_from_kernel_uses_the_given_kernel_class(kernel_type: type[Kernel]) -> None:
    dataset = _rng_dataset()

    kernel = LocalityConfiguration.from_kernel(dataset, _numerical("a"), kernel=kernel_type)

    assert type(kernel.locality) is kernel_type


def test_from_kernel_accepts_a_custom_kernel_class_and_a_factory() -> None:
    dataset = _rng_dataset()

    custom = LocalityConfiguration.from_kernel(dataset, _numerical("a"), kernel=ExponentialKernel)
    built = LocalityConfiguration.from_kernel(
        dataset, _numerical("a"), kernel=lambda bandwidth: ExponentialKernel(bandwidth * 4.0)
    )

    assert isinstance(custom.locality, ExponentialKernel)
    np.testing.assert_allclose(
        built.locality.bandwidth.widths, 2.0 * custom.locality.bandwidth.widths, rtol=1e-12
    )


def test_from_kernel_multiplies_every_silverman_width_by_the_factor() -> None:
    dataset = _rng_dataset()

    product = LocalityConfiguration.from_kernel(
        dataset, _numerical("a", "b"), bandwidth_factor=2.0
    ).locality

    widths = [factor.bandwidth.widths[0] for factor in product.factors]
    np.testing.assert_allclose(widths, 2.0 * _paper_widths(dataset[["a", "b"]].to_numpy()))


def test_from_kernel_wraps_cyclic_features() -> None:
    dataset = pd.DataFrame({"month": np.arange(1.0, 13.0), "temp": np.linspace(0.0, 1.0, 12)})

    product = LocalityConfiguration.from_kernel(
        dataset, _numerical("month", "temp"), periods={"month": 12}
    ).locality

    month, temp = product.factors
    assert isinstance(month, CyclicKernel)
    assert month.periods == (12.0,)
    assert type(temp) is NormalizedGaussianKernel
    # December and January are one month apart.
    assert month.locality([12.0], [1.0]) == pytest.approx(month.locality([1.0], [2.0]))


def test_from_kernel_applies_aitchison_aitken_to_categorical_features() -> None:
    dataset = pd.DataFrame({"island": ["A", "B", "C", "A"], "x": [0.0, 1.0, 2.0, 3.0]})
    island = CategoricalFeatureConfiguration.from_default(dataset, "island")

    kernel = LocalityConfiguration.from_kernel(dataset, [island], smoothing=0.25).locality

    assert isinstance(kernel, CategoricalKernel)
    assert kernel.levels == (3,)
    assert kernel.lambdas == (0.25,)
    assert kernel.locality([0.0], [0.0]) == pytest.approx(0.75)
    assert kernel.locality([0.0], [2.0]) == pytest.approx(0.125)


def test_from_kernel_smoothing_by_feature_defaults_to_a_tenth() -> None:
    dataset = pd.DataFrame({"u": ["A", "B", "A"], "v": ["x", "y", "z"]})
    features = [
        CategoricalFeatureConfiguration.from_default(dataset, "u"),
        CategoricalFeatureConfiguration.from_default(dataset, "v"),
    ]

    product = LocalityConfiguration.from_kernel(dataset, features, smoothing={"v": 0.5}).locality

    assert [factor.lambdas for factor in product.factors] == [(0.1,), (0.5,)]


@pytest.mark.parametrize(
    "kernel_type", [NormalizedGaussianKernel, EpanechnikovKernel, TriangularKernel, UniformKernel]
)
def test_from_kernel_is_the_cyclic_kernel_times_the_aitchison_aitken_factor(
    kernel_type: type[Kernel],
) -> None:
    dataset = _island_dataset()
    month = NumericalFeatureConfiguration("month", [1.0, 12.0])
    island = CategoricalFeatureConfiguration.from_default(dataset, "island")

    kernel = LocalityConfiguration.from_kernel(
        dataset, [month, island], kernel=kernel_type, periods={"month": 12}, smoothing=0.2
    ).locality
    cyclic = LocalityConfiguration.from_kernel(
        dataset, [month], kernel=kernel_type, periods={"month": 12}
    ).locality

    codes = island.encode(dataset["island"])
    for point in ([1.0, 0.0], [12.0, 2.0]):
        factors = np.where(codes == point[1], 0.8, 0.1)
        expected = cyclic.localities(np.array(point[:1]), dataset[["month"]].to_numpy())
        weights = kernel.localities(np.array(point), np.column_stack([dataset["month"], codes]))
        np.testing.assert_allclose(weights, expected * factors, rtol=1e-12)


def test_from_kernel_repairs_constant_features_and_single_rows_edge_case() -> None:
    dataset = _rng_dataset().assign(constant=7.0)

    constant = LocalityConfiguration.from_kernel(
        dataset, _numerical("constant"), kernel=UniformKernel, bandwidth_factor=3.0
    ).locality
    single = LocalityConfiguration.from_kernel(pd.DataFrame({"x": [2.0]}), _numerical("x"))
    one_category = CategoricalFeatureConfiguration("c", np.array(["A"]))
    indicator = LocalityConfiguration.from_kernel(pd.DataFrame({"c": ["A", "A"]}), [one_category])

    assert constant.bandwidth.widths.tolist() == [3.0]
    assert single.locality.bandwidth.widths.tolist() == [1.0]
    assert indicator.locality.locality([0.0], [0.0]) == pytest.approx(1.0)
    assert indicator.locality.locality([0.0], [-1.0]) == pytest.approx(0.0)
    assert isinstance(LocalityConfiguration.from_kernel(dataset, []).locality, UniformLocality)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"bandwidth_factor": 0.0}, ValueError, "bandwidth_factor"),
        ({"bandwidth_factor": "2"}, TypeError, "bandwidth_factor"),
        ({"periods": {"z": 12}}, ValueError, "numerical feature"),
        ({"periods": {"island": 12}}, ValueError, "numerical feature"),
        ({"periods": {"month": -1}}, ValueError, "positive"),
        ({"periods": [12]}, TypeError, "periods"),
        ({"smoothing": 0.9}, ValueError, "smoothing"),
        ({"smoothing": {"month": 0.1}}, ValueError, "categorical"),
        ({"smoothing": True}, TypeError, "real number"),
        ({"kernel": "gaussian"}, TypeError, "callable"),
        ({"kernel": lambda bandwidth: UniformLocality()}, TypeError, "DegeneratedKernel"),
        (
            {"kernel": lambda bandwidth: GaussianKernel(Bandwidth.from_diagonal(np.ones(2)))},
            ValueError,
            "expected 1",
        ),
    ],
)
def test_from_kernel_rejects_invalid_options(
    options: dict[str, object], error: type[Exception], match: str
) -> None:
    dataset = _island_dataset()
    features = [
        NumericalFeatureConfiguration("month", [1.0]),
        CategoricalFeatureConfiguration.from_default(dataset, "island"),
    ]

    with pytest.raises(error, match=match):
        LocalityConfiguration.from_kernel(dataset, features, **options)  # type: ignore[arg-type]


def test_from_kernel_rejects_missing_values_in_a_studied_category() -> None:
    dataset = pd.DataFrame({"c": ["A", None]})
    configuration = CategoricalFeatureConfiguration("c", np.array(["A"]))

    with pytest.raises(ValueError, match="'c'"):
        LocalityConfiguration.from_kernel(dataset, [configuration])


# ---------------------------------------------------------------------------
# from_covariance
# ---------------------------------------------------------------------------


def _correlated(n: int = 200) -> pd.DataFrame:
    values = np.random.default_rng(1).multivariate_normal([0.0, 0.0], [[1.0, 0.8], [0.8, 1.0]], n)
    return pd.DataFrame(values, columns=["a", "b"])


def test_from_covariance_scales_the_covariance_by_silverman_factor() -> None:
    dataset = _correlated()
    points = dataset.to_numpy()

    kernel = LocalityConfiguration.from_covariance(dataset, _numerical("a", "b")).locality

    scale = (4.0 / (4.0 * len(points))) ** (1.0 / 6.0)
    np.testing.assert_allclose(kernel.bandwidth.matrix, scale**2 * np.cov(points.T), rtol=1e-12)
    np.testing.assert_allclose(kernel.bandwidth.widths, _paper_widths(points), rtol=1e-12)
    assert kernel.bandwidth.matrix[0, 1] > 0.0


def test_from_covariance_follows_the_kernel_and_the_factor() -> None:
    dataset = _correlated()
    default = LocalityConfiguration.from_covariance(dataset, _numerical("a", "b")).locality

    wide = LocalityConfiguration.from_covariance(
        dataset, _numerical("a", "b"), kernel=EpanechnikovKernel, bandwidth_factor=2.0
    ).locality

    assert type(wide) is EpanechnikovKernel
    np.testing.assert_allclose(wide.bandwidth.matrix, 4.0 * default.bandwidth.matrix)


def test_from_covariance_of_one_feature_is_its_silverman_kernel_edge_case() -> None:
    dataset = _rng_dataset()

    covariance = LocalityConfiguration.from_covariance(dataset, _numerical("a")).locality
    kernel = LocalityConfiguration.from_kernel(dataset, _numerical("a")).locality

    np.testing.assert_allclose(covariance.bandwidth.matrix, kernel.bandwidth.matrix, rtol=1e-12)


def _categorical_features(dataset: pd.DataFrame) -> list[object]:
    return [
        NumericalFeatureConfiguration("month", [1.0]),
        CategoricalFeatureConfiguration.from_default(dataset, "island"),
    ]


@pytest.mark.parametrize(
    ("dataset", "features", "match"),
    [
        (_island_dataset(), _categorical_features, "categorical"),
        (
            pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 3.0]}),
            lambda _: _numerical("a", "b"),
            "singular",
        ),
        (pd.DataFrame({"a": [1.0], "b": [3.0]}), lambda _: _numerical("a", "b"), "two rows"),
        (pd.DataFrame({"a": [1.0, 2.0]}), lambda _: [], "at least one feature"),
    ],
)
def test_from_covariance_rejects_unusable_features(
    dataset: pd.DataFrame, features: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        LocalityConfiguration.from_covariance(dataset, features(dataset))  # type: ignore[operator]


# ---------------------------------------------------------------------------
# from_product
# ---------------------------------------------------------------------------


def test_from_product_concatenates_features_and_multiplies_localities() -> None:
    dataset = _correlated().assign(island=np.tile(["A", "B"], 100))
    island = CategoricalFeatureConfiguration.from_default(dataset, "island")
    joint = LocalityConfiguration.from_covariance(dataset, _numerical("a", "b"))
    categorical = LocalityConfiguration.from_kernel(dataset, [island])

    product = LocalityConfiguration.from_product([joint, categorical])

    assert product.study_features == ("a", "b", "island")
    assert product.locality.dimensions == (2, 1)
    point, other = np.array([0.0, 0.0, 0.0]), np.array([0.3, 0.1, 1.0])
    expected = joint.locality.locality(point[:2], other[:2]) * 0.1
    assert product.locality.locality(point, other) == pytest.approx(expected)


def test_from_product_sizes_localities_of_any_dimension() -> None:
    uniform = LocalityConfiguration(["a", "b"], UniformLocality(0.5))
    kernel = LocalityConfiguration.from_kernel(_rng_dataset(), _numerical("c"))

    product = LocalityConfiguration.from_product([uniform, kernel])

    assert product.locality.dimensions == (2, 1)


def test_from_product_of_one_configuration_edge_case() -> None:
    kernel = LocalityConfiguration.from_kernel(_rng_dataset(), _numerical("a"))

    product = LocalityConfiguration.from_product([kernel])

    assert product.study_features == ("a",)
    assert product.locality.factors == (kernel.locality,)


@pytest.mark.parametrize(
    ("entries", "error", "match"),
    [
        ([], ValueError, "empty"),
        (["kernel"], TypeError, "LocalityConfiguration"),
        ([LocalityConfiguration([], UniformLocality())], ValueError, "compare a feature"),
        (
            [
                LocalityConfiguration(["a"], UniformLocality()),
                LocalityConfiguration(["a"], UniformLocality()),
            ],
            ValueError,
            "repeats",
        ),
    ],
)
def test_from_product_rejects_invalid_entries(
    entries: list[object], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        LocalityConfiguration.from_product(entries)  # type: ignore[arg-type]


def test_localities_are_usable_as_plain_localities() -> None:
    configuration = LocalityConfiguration.from_kernel(_rng_dataset(), _numerical("a"))

    assert isinstance(configuration.locality, Locality)
    assert configuration.locality.max_locality() > 0.0
    assert pi > 3.0
