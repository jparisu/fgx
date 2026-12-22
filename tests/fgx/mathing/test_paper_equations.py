"""Oracle tests: ``fgx.mathing`` against plain NumPy/SciPy versions of the paper equations.

Paper: "Distribution-Aware Feature Response Explanations" (Paris-Uhryn,
Martinez-Munoz, Alaiz). Equation numbers follow the paper:

- Eq. (2): practical PDP, ``mean_i f(x_S, x_C^(i))``.
- Eq. (4): toy model ``g(x1, x2) = sin(x1) + x2``.
- Eq. (6): product-kernel KDE of ``p(x)``.
- Eq. (7): l-PDP, ``sum_i f(x_S, x_C^(i)) K_HS(x_S, x_S^(i)) / sum_i K_HS(x_S, x_S^(i))``.
- Eq. (8): classification l-PDP per class (sums to 1 over the classes).
- Eq. (10): Aitchison-Aitken categorical kernel.
- Unnumbered: Gaussian kernel ``K_H``, Silverman's diagonal bandwidth, the
  normalization factor ``K_{x_S} ~= N p(x_S)``, m-PDP and the cyclic kernel.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from scipy import stats

from fgx.mathing.localiting import UniformLocality, silverman_bandwidth
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CategoricalKernel,
    CyclicKernel,
    GaussianKernel,
    NormalizedGaussianKernel,
)
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality
from fgx.mathing.randoming import RandomGenerator, get_default_rng, resolve_rng, set_seed


@pytest.fixture(autouse=True)
def _restore_default_seed() -> Iterator[None]:
    """Leave the library-wide default generator as it is at import time."""
    yield
    set_seed(42)


def _data(n: int, d: int, seed: int = 0) -> np.ndarray:
    """Return reproducible correlated sample data of shape ``(n, d)``."""
    rng = np.random.Generator(np.random.PCG64(seed))
    base = rng.normal(size=(n, d)) * np.arange(1.0, d + 1.0)
    return base + 0.3 * base[:, :1]


def _paper_gaussian(x: np.ndarray, references: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Plain NumPy paper Gaussian kernel ``det(H)^-1/2 (2 pi)^-d/2 exp(-1/2 q)``."""
    dimension = matrix.shape[0]
    difference = references - x
    quadratic = np.einsum("ni,ij,nj->n", difference, np.linalg.inv(matrix), difference)
    constant = np.linalg.det(matrix) ** -0.5 * (2.0 * np.pi) ** (-dimension / 2.0)
    return constant * np.exp(-0.5 * quadratic)


# ---------------------------------------------------------------------------
# Gaussian kernel with the paper normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "matrix",
    [np.array([[0.49]]), np.array([[0.8, 0.0], [0.0, 2.5]]), np.array([[1.0, 0.3], [0.3, 0.5]])],
)
def test_normalized_gaussian_kernel_matches_scipy_multivariate_normal(matrix: np.ndarray) -> None:
    dimension = matrix.shape[0]
    references = _data(50, dimension)
    point = np.full(dimension, 0.25)
    kernel = NormalizedGaussianKernel(Bandwidth(matrix))

    expected = np.array([stats.multivariate_normal(ref, matrix).pdf(point) for ref in references])

    assert np.allclose(kernel.localities(point, references), expected, rtol=1e-12, atol=0.0)
    assert np.allclose(
        [kernel.locality(point, ref) for ref in references], expected, rtol=1e-12, atol=0.0
    )
    assert np.allclose(
        kernel.localities(point, references), _paper_gaussian(point, references, matrix)
    )


def test_gaussian_kernel_matches_the_paper_kernel_for_one_studied_feature() -> None:
    references = _data(40, 1)
    kernel = GaussianKernel(Bandwidth.from_widths(np.array([0.6])))

    expected = stats.norm(loc=references[:, 0], scale=0.6).pdf(1.1)

    assert np.allclose(kernel.localities(np.array([1.1]), references), expected, rtol=1e-12)


def test_diagonal_gaussian_kernel_is_a_product_of_one_dimensional_kernels() -> None:
    """Product-kernel structure of the KDE of p(x), paper Eq. (6)."""
    references = _data(30, 3)
    point = np.array([0.1, -0.4, 0.9])
    kernel = NormalizedGaussianKernel(Bandwidth.from_widths(np.array([0.5, 1.2, 2.0])))

    product = np.ones(30)
    for dimension in range(3):
        marginal = kernel.marginal(dimension)
        product *= marginal.localities(point[[dimension]], references[:, [dimension]])

    assert np.allclose(kernel.localities(point, references), product, rtol=1e-12)


def test_normalization_factor_estimates_n_times_the_density() -> None:
    """K_{x_S} = sum_i K_HS(x_S, x_S^(i)) ~= N p(x_S) (unnumbered, after Eq. (7)).

    Stratified N(0, 1) references make the estimate deterministic: the KDE
    then equals the smoothed density N(0, 1 + h^2) up to discretization error.
    """
    sample_count = 20_000
    references = stats.norm.ppf((np.arange(sample_count) + 0.5) / sample_count).reshape(-1, 1)
    bandwidth = Bandwidth.from_silverman(references)
    kernel = NormalizedGaussianKernel(bandwidth)
    smoothed = stats.norm(scale=np.sqrt(1.0 + bandwidth.widths[0] ** 2))

    for x in (-1.5, 0.0, 0.7):
        normalization = float(np.sum(kernel.localities(np.array([x]), references)))
        assert normalization / sample_count == pytest.approx(smoothed.pdf(x), rel=1e-3)
        assert normalization / sample_count == pytest.approx(stats.norm.pdf(x), rel=0.03)


# ---------------------------------------------------------------------------
# Silverman's diagonal bandwidth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_silverman_matches_the_paper_formula(dimension: int) -> None:
    data = _data(250, dimension, seed=dimension)
    sample_count = data.shape[0]
    sigma = np.std(data, axis=0, ddof=1)
    expected = (4.0 / ((dimension + 2) * sample_count)) ** (1.0 / (dimension + 4)) * sigma

    assert np.allclose(silverman_bandwidth(data), expected, rtol=1e-12)
    assert np.allclose(np.diag(Bandwidth.from_silverman(data).matrix), expected**2, rtol=1e-12)
    assert np.allclose(Bandwidth.from_silverman(data).matrix, np.diag(expected**2))


def test_silverman_univariate_rule_is_the_1_06_approximation() -> None:
    data = _data(300, 1)
    exact = (4.0 / (3.0 * 300)) ** 0.2 * np.std(data, ddof=1)

    assert silverman_bandwidth(data)[0] == pytest.approx(exact, rel=1e-12)
    assert silverman_bandwidth(data)[0] == pytest.approx(
        1.06 * np.std(data, ddof=1) * 300**-0.2, rel=1e-3
    )


# ---------------------------------------------------------------------------
# Aitchison-Aitken categorical kernel, paper Eq. (10)
# ---------------------------------------------------------------------------


def _aitchison_aitken(smoothing: float, gamma: int) -> tuple[float, float]:
    kernel = CategoricalKernel(
        GaussianKernel(Bandwidth.from_value(1.0)), levels=[gamma], lambdas=[smoothing]
    )
    scale = GaussianKernel(Bandwidth.from_value(1.0)).max_locality()
    same = kernel.locality(np.array([1.0]), np.array([1.0])) / scale
    other = kernel.locality(np.array([1.0]), np.array([2.0])) / scale
    return same, other


def test_aitchison_aitken_lambda_zero_is_the_indicator_kernel() -> None:
    assert _aitchison_aitken(0.0, 3) == pytest.approx((1.0, 0.0))


def test_aitchison_aitken_lambda_one_sixth_with_three_categories() -> None:
    same, other = _aitchison_aitken(1.0 / 6.0, 3)

    assert same == pytest.approx(5.0 / 6.0)
    assert other == pytest.approx(1.0 / 12.0)
    assert same / other == pytest.approx(10.0)


@pytest.mark.parametrize("gamma", [2, 3, 5])
def test_aitchison_aitken_maximum_lambda_weighs_every_category_equally(gamma: int) -> None:
    same, other = _aitchison_aitken((gamma - 1) / gamma, gamma)

    assert same == pytest.approx(1.0 / gamma)
    assert other == pytest.approx(1.0 / gamma)


def test_aitchison_aitken_weights_sum_to_one_over_the_categories() -> None:
    gamma = 4
    kernel = CategoricalKernel(
        GaussianKernel(Bandwidth.from_value(1.0)), levels=[gamma], lambdas=[0.3]
    )
    scale = GaussianKernel(Bandwidth.from_value(1.0)).max_locality()
    categories = np.arange(gamma, dtype=float).reshape(-1, 1)

    assert np.sum(kernel.localities(np.array([2.0]), categories)) / scale == pytest.approx(1.0)


def test_aitchison_aitken_lambda_above_maximum_is_rejected() -> None:
    with pytest.raises(ValueError):
        CategoricalKernel(
            GaussianKernel(Bandwidth.from_value(1.0)), levels=[3], lambdas=[2.0 / 3.0 + 1e-9]
        )


# ---------------------------------------------------------------------------
# Cyclic kernel: shortest distance modulo the period
# ---------------------------------------------------------------------------


def test_cyclic_kernel_december_january_equals_january_february() -> None:
    kernel = CyclicKernel(GaussianKernel(Bandwidth.from_value(1.0)), periods=[12.0])
    december, january, february = np.array([12.0]), np.array([1.0]), np.array([2.0])

    dec_jan = kernel.locality(december, january)

    assert dec_jan == pytest.approx(kernel.locality(january, february))
    assert dec_jan == pytest.approx(stats.norm.pdf(1.0))


def test_cyclic_kernel_uses_the_paper_min_mod_distance() -> None:
    period = 12.0
    kernel = CyclicKernel(GaussianKernel(Bandwidth.from_value(4.0)), periods=[period])
    months = np.arange(1.0, 13.0).reshape(-1, 1)

    for x in (1.0, 6.5, 12.0):
        distance = np.minimum((x - months[:, 0]) % period, (months[:, 0] - x) % period)
        expected = stats.norm.pdf(distance, scale=2.0)
        assert np.allclose(kernel.localities(np.array([x]), months), expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Estimators built on the localities: PDP, l-PDP, classification l-PDP, m-PDP
# ---------------------------------------------------------------------------


def _toy_ice(grid: np.ndarray, complement: np.ndarray) -> np.ndarray:
    """ICE values f(x_S, x_C^(i)) of the toy model g = sin(x1) + x2, paper Eq. (4)."""
    return np.sin(grid)[:, None] + complement[None, :]


def _toy_dataset() -> tuple[np.ndarray, np.ndarray]:
    rng = RandomGenerator(5)
    x1 = rng.uniform(-np.pi, np.pi, n=300)
    x2 = x1 + rng.uniform(-np.pi / 4.0, np.pi / 4.0, n=300)
    return x1, x2


def test_l_pdp_with_library_weights_matches_the_plain_numpy_estimator() -> None:
    """l-PDP estimator, paper Eq. (7), with the paper's Gaussian kernel and Silverman h."""
    x1, x2 = _toy_dataset()
    grid = np.linspace(-np.pi, np.pi, 25)
    ice = _toy_ice(grid, x2)
    kernel = NormalizedGaussianKernel(Bandwidth.from_silverman(x1))

    weights = np.vstack([kernel.localities(np.array([g]), x1.reshape(-1, 1)) for g in grid])
    library = np.sum(ice * weights, axis=1) / np.sum(weights, axis=1)

    h = (4.0 / (3.0 * x1.size)) ** 0.2 * np.std(x1, ddof=1)
    reference_weights = np.exp(-0.5 * ((grid[:, None] - x1[None, :]) / h) ** 2) / (
        h * np.sqrt(2.0 * np.pi)
    )
    reference = np.sum(ice * reference_weights, axis=1) / np.sum(reference_weights, axis=1)

    assert np.allclose(weights, reference_weights, rtol=1e-12)
    assert np.allclose(library, reference, rtol=1e-12)


def test_uniform_locality_turns_l_pdp_into_the_practical_pdp() -> None:
    """With a constant kernel, Eq. (7) reduces to the practical PDP, paper Eq. (2)."""
    x1, x2 = _toy_dataset()
    grid = np.linspace(-np.pi, np.pi, 11)
    ice = _toy_ice(grid, x2)

    weights = np.vstack(
        [UniformLocality().localities(np.array([g]), x1.reshape(-1, 1)) for g in grid]
    )

    assert np.allclose(np.sum(ice * weights, axis=1) / np.sum(weights, axis=1), ice.mean(axis=1))


def test_classification_l_pdp_sums_to_one_over_the_classes() -> None:
    """Classification l-PDP per class, paper Eq. (8)."""
    x1, x2 = _toy_dataset()
    grid = np.linspace(-np.pi, np.pi, 15)
    positive = 1.0 / (1.0 + np.exp(-_toy_ice(grid, x2)))
    kernel = GaussianKernel(Bandwidth.from_silverman(x1))
    weights = np.vstack([kernel.localities(np.array([g]), x1.reshape(-1, 1)) for g in grid])

    per_class = [
        np.sum(probability * weights, axis=1) / np.sum(weights, axis=1)
        for probability in (positive, 1.0 - positive)
    ]

    assert np.allclose(per_class[0] + per_class[1], 1.0, atol=1e-12)


def test_m_pdp_with_marginal_locality_is_the_mean_over_the_same_bin() -> None:
    """m-PDP: mean over the instances whose x_S^(i) lies in the bin R(x_S)."""
    x1, x2 = _toy_dataset()
    bins = BinLimits.from_silverman_bins(x1.reshape(-1, 1))
    locality = MarginalLocality.from_bin_limits(bins, dimension_independence="multiplication")
    edges = bins.limits[0]
    grid = np.linspace(edges[0], edges[-1], 40)
    ice = _toy_ice(grid, x2)

    weights = np.vstack([locality.localities(np.array([g]), x1.reshape(-1, 1)) for g in grid])
    library = np.sum(ice * weights, axis=1) / np.sum(weights, axis=1)

    n_bins = edges.size - 1
    grid_bins = np.clip(np.searchsorted(edges, grid, side="right") - 1, 0, n_bins - 1)
    data_bins = np.clip(np.searchsorted(edges, x1, side="right") - 1, 0, n_bins - 1)
    reference = np.array([ice[row, data_bins == grid_bins[row]].mean() for row in range(grid.size)])

    assert np.allclose(library, reference, rtol=1e-12)


# ---------------------------------------------------------------------------
# Reproducibility: truncated normal and the RandomGenerator contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mean", "std", "low", "high"),
    [(0.0, 2.0 * np.pi / 5.0, -np.pi, np.pi), (1.0, 2.0, 0.0, 1.5), (0.0, 1.0, 0.5, np.inf)],
)
def test_truncated_normal_stays_in_bounds_with_the_analytic_mean(
    mean: float, std: float, low: float, high: float
) -> None:
    draws = RandomGenerator(3).truncated_normal(mean, std, low, high, n=40_000)
    analytic = stats.truncnorm((low - mean) / std, (high - mean) / std, loc=mean, scale=std)

    assert np.all((draws >= low) & (draws <= high))
    assert draws.mean() == pytest.approx(analytic.mean(), abs=4.0 * analytic.std() / 200.0)


def test_same_seed_gives_identical_sequences() -> None:
    first, second = RandomGenerator(2024), RandomGenerator(2024)

    assert np.array_equal(first.rand(10), second.rand(10))
    assert np.array_equal(first.gaussian(0.0, 1.0, 10), second.gaussian(0.0, 1.0, 10))
    assert np.array_equal(
        first.truncated_normal(0.0, 1.0, -1.0, 1.0, 10),
        second.truncated_normal(0.0, 1.0, -1.0, 1.0, 10),
    )
    assert first.derive_seed() == second.derive_seed()


def test_set_seed_resets_the_global_default() -> None:
    set_seed(99)
    first = get_default_rng().rand(6)
    get_default_rng().rand(50)
    set_seed(99)

    assert np.array_equal(get_default_rng().rand(6), first)


def test_resolve_rng_semantics() -> None:
    rng = RandomGenerator(1)

    assert resolve_rng(None) is get_default_rng()
    assert resolve_rng(rng) is rng
    assert resolve_rng(7).seed == 7
    with pytest.raises(TypeError):
        resolve_rng(np.random.default_rng(0))  # type: ignore[arg-type]
