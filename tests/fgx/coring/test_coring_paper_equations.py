"""Paper reference tests for the coring layer.

Each test builds an explanation through the public coring API and compares it
with an independent plain-NumPy implementation of the paper equation it
implements ("Distribution-Aware Feature Response Explanations"):

- PDP, paper Eq. (2): ``PDP(x_S) = 1/N sum_i f(x_S, x_C^(i))``.
- l-PDP, paper Eq. (7): ``sum_i f(x_S, x_C^(i)) K(x_S, x_S^(i)) / K_{x_S}``
  with the normalization factor ``K_{x_S} = sum_i K(x_S, x_S^(i)) ~= N p(x_S)``,
  the Gaussian kernel and Silverman's diagonal bandwidth
  ``h_j = (4 / ((|S| + 2) N))^(1 / (|S| + 4)) sigma_j``.
- m-PDP: the mean over the instances whose ``x_S^(i)`` lies in the bin of
  ``x_S``.
- Classification l-PDP, paper Eq. (8), with ``g_c = sigmoid(g)`` (paper
  Eq. (9)) on the toy model ``g(x1, x2) = sin(x1) + x2`` (paper Eq. (4)).
- Categorical kernel, paper Eq. (10) (Aitchison-Aitken).
- Cyclic kernel: shortest distance modulo the period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.configuring.localiting import LocalityConfiguration, default_localities
from fgx.coring.summarizing import ExplanationSummary
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    EpanechnikovKernel,
    NormalizedGaussianKernel,
)
from fgx.mathing.randoming import RandomGenerator

N_INSTANCES = 200


def _toy_dataset(n: int = N_INSTANCES, seed: int = 7) -> pd.DataFrame:
    """Correlated toy data: x1 ~ U(-pi, pi), x2 ~ U(x1 - pi/2, x1 + pi/2)."""
    rng = RandomGenerator(seed).numpy
    x1 = rng.uniform(-np.pi, np.pi, n)
    x2 = x1 + rng.uniform(-np.pi / 2.0, np.pi / 2.0, n)
    return pd.DataFrame({"x1": x1, "x2": x2})


def _g(frame: pd.DataFrame) -> np.ndarray:
    """Toy model of paper Eq. (4): g(x1, x2) = sin(x1) + x2."""
    return np.sin(frame["x1"].to_numpy(float)) + frame["x2"].to_numpy(float)


def _summary(
    dataset: pd.DataFrame,
    configuration: NumericalFeatureConfiguration | CategoricalFeatureConfiguration,
    locality: str,
    model=_g,  # type: ignore[no-untyped-def]
    **options: object,
) -> ExplanationSummary:
    """Return the summary of one locality; ``options`` go to ``default_localities``."""
    localities = default_localities(dataset, [configuration], **options)  # type: ignore[arg-type]
    context = ExplanationContext(
        ExplanationConfiguration(
            RegressionBaseConfiguration(model, dataset), [configuration], localities
        )
    )
    return ExplanationSummary(context.generate(locality), configuration.study_feature)


def _context_with(
    dataset: pd.DataFrame, feature: NumericalFeatureConfiguration, name: str, locality: object
) -> ExplanationContext:
    """Return a context with the default localities plus ``locality`` under ``name``."""
    localities = default_localities(dataset, [feature])
    localities[name] = LocalityConfiguration([feature.study_feature], locality)  # type: ignore[arg-type]
    return ExplanationContext(
        ExplanationConfiguration(RegressionBaseConfiguration(_g, dataset), [feature], localities)
    )


def _ice_matrix(model, dataset: pd.DataFrame, feature: str, grid: np.ndarray) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Return f(x_S = grid[g], x_C^(i)) as a (G, N) matrix (independent reference)."""
    rows = []
    for value in grid:
        frame = dataset.copy()
        frame[feature] = value
        rows.append(np.asarray(model(frame), dtype=float))
    return np.vstack(rows)


def _silverman(values: np.ndarray, dimensions: int) -> np.ndarray:
    n = values.shape[0]
    factor = (4.0 / ((dimensions + 2.0) * n)) ** (1.0 / (dimensions + 4.0))
    return factor * np.std(values, axis=0, ddof=1)


def _gaussian_weights(grid: np.ndarray, data: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Paper Gaussian kernel K_H with diagonal H = diag(h^2), as a (G, N) matrix."""
    grid = grid.reshape(len(grid), -1)
    data = data.reshape(len(data), -1)
    scaled = (grid[:, None, :] - data[None, :, :]) / widths
    density = np.exp(-0.5 * np.sum(scaled**2, axis=-1))
    return density / (np.prod(widths) * (2.0 * np.pi) ** (grid.shape[1] / 2.0))


# ---------------------------------------------------------------------------
# PDP, paper Eq. (2)
# ---------------------------------------------------------------------------


def test_pdp_eq2_is_the_mean_ice_prediction() -> None:
    dataset = _toy_dataset()
    grid = np.linspace(-np.pi, np.pi, 50)

    summary = _summary(dataset, NumericalFeatureConfiguration("x1", grid), "uniform")

    expected = _ice_matrix(_g, dataset, "x1", grid).mean(axis=1)
    np.testing.assert_allclose(summary.pdp_curve().y, expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(summary.pdp_curve().y, np.sin(grid) + dataset["x2"].mean())


# ---------------------------------------------------------------------------
# l-PDP, paper Eq. (7), and the normalization factor
# ---------------------------------------------------------------------------


def test_lpdp_eq7_matches_the_nadaraya_watson_reference() -> None:
    dataset = _toy_dataset()
    grid = np.linspace(-np.pi, np.pi, 60)
    x1 = dataset["x1"].to_numpy()

    summary = _summary(dataset, NumericalFeatureConfiguration("x1", grid), "kernel")

    weights = _gaussian_weights(grid, x1, _silverman(x1.reshape(-1, 1), 1))
    ice = _ice_matrix(_g, dataset, "x1", grid)
    expected = np.sum(ice * weights, axis=1) / np.sum(weights, axis=1)
    np.testing.assert_allclose(summary.pdp_curve().y, expected, rtol=1e-12)
    np.testing.assert_allclose(summary.normalization_factor(), weights.sum(axis=1), rtol=1e-12)


def test_normalization_factor_is_n_times_the_kde_density() -> None:
    dataset = _toy_dataset()
    grid = np.linspace(-3.0 * np.pi, 3.0 * np.pi, 4001)

    summary = _summary(dataset, NumericalFeatureConfiguration("x1", grid), "kernel")

    density = summary.normalization_factor() / N_INSTANCES
    integral = np.sum((density[1:] + density[:-1]) / 2.0 * np.diff(grid))
    assert integral == pytest.approx(1.0, abs=1e-6)
    assert summary.reliability().max() == pytest.approx(1.0)


def test_lpdp_two_features_uses_the_joint_silverman_bandwidth() -> None:
    dataset = _toy_dataset(80)
    g1 = np.linspace(-2.0, 2.0, 5)
    g2 = np.linspace(-3.0, 3.0, 4)
    context = ExplanationContext(
        ExplanationConfiguration(
            RegressionBaseConfiguration(_g, dataset),
            [NumericalFeatureConfiguration("x1", g1), NumericalFeatureConfiguration("x2", g2)],
        )
    )

    explanation = context.generate("kernel")

    data = dataset[["x1", "x2"]].to_numpy()
    points = np.array([[a, b] for a in g1 for b in g2])
    weights = _gaussian_weights(points, data, _silverman(data, 2))
    ice = np.sin(points[:, :1]) + points[:, 1:] + 0.0 * data[:, 0]
    expected = np.sum(ice * weights, axis=1) / np.sum(weights, axis=1)
    localities = np.asarray(explanation.weights._values, dtype=float).reshape(-1, 80)
    predictions = np.asarray(explanation.for_class("target").predictions._values).reshape(-1, 80)
    np.testing.assert_allclose(localities, weights, rtol=1e-12)
    np.testing.assert_allclose(
        np.sum(predictions * localities, axis=1) / localities.sum(axis=1), expected, rtol=1e-12
    )
    np.testing.assert_allclose(
        explanation.normalization_factor()._values.reshape(-1), weights.sum(axis=1), rtol=1e-12
    )


def test_weighted_std_band_matches_the_reference() -> None:
    dataset = _toy_dataset()
    grid = np.linspace(-np.pi, np.pi, 40)
    x1 = dataset["x1"].to_numpy()

    summary = _summary(dataset, NumericalFeatureConfiguration("x1", grid), "kernel")

    weights = _gaussian_weights(grid, x1, _silverman(x1.reshape(-1, 1), 1))
    ice = _ice_matrix(_g, dataset, "x1", grid)
    mean = np.sum(ice * weights, axis=1) / weights.sum(axis=1)
    std = np.sqrt(np.sum(weights * (ice - mean[:, None]) ** 2, axis=1) / weights.sum(axis=1))
    for k in (1.0, 2.0):
        band = summary.band("std", k=k)
        np.testing.assert_allclose(band.lower, mean - k * std, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(band.upper, mean + k * std, rtol=1e-10, atol=1e-12)


def test_pdp_is_lpdp_with_an_infinitely_wide_kernel() -> None:
    dataset = _toy_dataset()
    context = _context_with(
        dataset,
        NumericalFeatureConfiguration("x1", np.linspace(-np.pi, np.pi, 30)),
        "wide",
        NormalizedGaussianKernel(Bandwidth.from_widths(np.array([1e6]))),
    )

    wide = ExplanationSummary(context.generate("wide"), "x1").pdp_curve().y
    pdp = ExplanationSummary(context.generate("uniform"), "x1").pdp_curve().y

    np.testing.assert_allclose(wide, pdp, rtol=1e-9, atol=1e-9)


def test_lpdp_is_unchanged_by_a_constant_non_studied_column() -> None:
    dataset = _toy_dataset()
    grid = np.linspace(-np.pi, np.pi, 30)
    with_constant = dataset.assign(x3=1.5)

    def model(frame: pd.DataFrame) -> np.ndarray:
        return _g(frame) + (frame["x3"].to_numpy(float) if "x3" in frame else 1.5)

    for locality in ("kernel", "marginal"):
        plain = _summary(dataset, NumericalFeatureConfiguration("x1", grid), locality, model)
        constant = _summary(
            with_constant, NumericalFeatureConfiguration("x1", grid), locality, model
        )
        np.testing.assert_allclose(constant.pdp_curve().y, plain.pdp_curve().y, rtol=1e-12)
        np.testing.assert_allclose(
            constant.normalization_factor(), plain.normalization_factor(), rtol=1e-12
        )


def test_lpdp_is_nan_where_no_instance_has_a_positive_weight() -> None:
    rng = RandomGenerator(3).numpy
    x1 = np.concatenate([rng.uniform(-3.0, -1.0, 50), rng.uniform(1.0, 3.0, 50)])
    dataset = pd.DataFrame({"x1": x1, "x2": rng.normal(0.0, 1.0, 100)})
    context = _context_with(
        dataset,
        NumericalFeatureConfiguration("x1", np.array([-2.0, 0.0, 2.0])),
        "compact",
        EpanechnikovKernel(Bandwidth.from_widths(np.array([0.5]))),
    )

    summary = ExplanationSummary(context.generate("compact"), "x1")

    y = summary.pdp_curve().y
    assert np.isfinite(y[[0, 2]]).all()
    assert np.isnan(y[1])
    assert summary.normalization_factor()[1] == 0.0
    assert np.isnan(summary.band("std").lower[1])


# ---------------------------------------------------------------------------
# m-PDP
# ---------------------------------------------------------------------------


def test_mpdp_is_the_mean_over_the_instances_in_the_same_bin() -> None:
    dataset = _toy_dataset()
    grid = np.linspace(-np.pi, np.pi, 70)
    x1 = dataset["x1"].to_numpy()

    summary = _summary(dataset, NumericalFeatureConfiguration("x1", grid), "marginal")

    width = _silverman(x1.reshape(-1, 1), 1)[0]
    n_bins = max(int(round((x1.max() - x1.min()) / width)), 1)
    limits = np.linspace(x1.min(), x1.max(), n_bins + 1)

    def bin_of(values: np.ndarray) -> np.ndarray:
        index = np.clip(np.searchsorted(limits, values, side="right") - 1, 0, n_bins - 1)
        outside = (values < limits[0]) | (values > limits[-1])
        return np.where(outside, -1, index)

    ice = _ice_matrix(_g, dataset, "x1", grid)
    grid_bins, data_bins = bin_of(grid), bin_of(x1)
    expected = np.array(
        [
            ice[g, data_bins == grid_bins[g]].mean() if grid_bins[g] >= 0 else np.nan
            for g in range(grid.size)
        ]
    )
    np.testing.assert_allclose(summary.pdp_curve().y, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Classification l-PDP, paper Eq. (8)
# ---------------------------------------------------------------------------


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _binary_model(frame: pd.DataFrame) -> np.ndarray:
    """g_c = sigmoid(g) (paper Eq. (9)) and its complement."""
    probability = _sigmoid(_g(frame))
    return np.column_stack([1.0 - probability, probability])


def _three_class_model(frame: pd.DataFrame) -> np.ndarray:
    scores = np.column_stack([_g(frame), frame["x1"].to_numpy(float), np.zeros(len(frame))])
    exponentials = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exponentials / exponentials.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("model", [_binary_model, _three_class_model])
def test_classification_lpdp_eq8_sums_to_one_and_matches_reference(model) -> None:  # type: ignore[no-untyped-def]
    dataset = _toy_dataset()
    grid = np.linspace(-np.pi, np.pi, 30)
    base = ClassificationBaseConfiguration(model, dataset)
    explanation = ExplanationContext(
        ExplanationConfiguration(base, [NumericalFeatureConfiguration("x1", grid)])
    ).generate("kernel")
    x1 = dataset["x1"].to_numpy()
    weights = _gaussian_weights(grid, x1, _silverman(x1.reshape(-1, 1), 1))

    curves = []
    for index, name in enumerate(base.classes()):
        curve = ExplanationSummary(explanation, "x1", class_selector=name).pdp_curve().y
        ice = np.vstack(
            [model(dataset.assign(x1=value))[:, index] for value in grid]  # type: ignore[operator]
        )
        expected = np.sum(ice * weights, axis=1) / weights.sum(axis=1)
        np.testing.assert_allclose(curve, expected, rtol=1e-12)
        curves.append(curve)

    np.testing.assert_allclose(np.sum(curves, axis=0), 1.0, rtol=0.0, atol=1e-12)


def test_binary_classification_std_is_the_same_for_both_classes() -> None:
    dataset = _toy_dataset()
    base = ClassificationBaseConfiguration(_binary_model, dataset)
    explanation = ExplanationContext(
        ExplanationConfiguration(
            base, [NumericalFeatureConfiguration("x1", np.linspace(-3, 3, 20))]
        )
    ).generate("kernel")

    widths = []
    for name in base.classes():
        band = ExplanationSummary(explanation, "x1", class_selector=name).band("std")
        widths.append(band.upper - band.lower)

    np.testing.assert_allclose(widths[0], widths[1], rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------------------
# Categorical kernel, paper Eq. (10)
# ---------------------------------------------------------------------------


def _island_dataset() -> pd.DataFrame:
    rng = RandomGenerator(11).numpy
    island = rng.choice(np.array(["Biscoe", "Dream", "Torgersen"]), size=90, p=[0.5, 0.3, 0.2])
    bill = rng.normal(40.0, 4.0, 90) + (island == "Dream") * 5.0
    return pd.DataFrame({"island": island, "bill": bill})


def _island_model(frame: pd.DataFrame) -> np.ndarray:
    effect = frame["island"].map({"Biscoe": 0.0, "Dream": 2.0, "Torgersen": -1.0})
    return effect.to_numpy(float) + 0.1 * frame["bill"].to_numpy(float)


def test_categorical_lpdp_with_zero_smoothing_is_the_conditional_mean() -> None:
    dataset = _island_dataset()
    configuration = CategoricalFeatureConfiguration.from_default(dataset, "island")

    summary = _summary(dataset, configuration, "kernel", _island_model, smoothing=0.0)

    categories = configuration.feature_values
    ice = _ice_matrix(_island_model, dataset, "island", categories)
    island = dataset["island"].to_numpy()
    expected = [ice[k, island == category].mean() for k, category in enumerate(categories)]
    counts = [np.sum(island == category) for category in categories]
    np.testing.assert_allclose(summary.pdp_curve().y, expected, rtol=1e-12)
    np.testing.assert_allclose(summary.normalization_factor(), counts, rtol=1e-12)


def test_categorical_lpdp_with_uniform_smoothing_is_the_pdp() -> None:
    dataset = _island_dataset()
    configuration = CategoricalFeatureConfiguration.from_default(dataset, "island")

    kernel = _summary(dataset, configuration, "kernel", _island_model, smoothing=2.0 / 3.0)
    uniform = _summary(dataset, configuration, "uniform", _island_model)

    np.testing.assert_allclose(kernel.pdp_curve().y, uniform.pdp_curve().y, rtol=1e-12)


def test_categorical_kernel_eq10_weights_same_and_other_categories() -> None:
    dataset = _island_dataset()
    smoothing = 1.0 / 6.0
    configuration = CategoricalFeatureConfiguration.from_default(dataset, "island")

    summary = _summary(dataset, configuration, "kernel", _island_model, smoothing=smoothing)

    island = dataset["island"].to_numpy()
    same = 1.0 - smoothing
    other = smoothing / (3 - 1)
    assert (same, other) == pytest.approx((5.0 / 6.0, 1.0 / 12.0))
    weights = np.array(
        [np.where(island == category, same, other) for category in configuration.feature_values]
    )
    ice = _ice_matrix(_island_model, dataset, "island", configuration.feature_values)
    np.testing.assert_allclose(summary.normalization_factor(), weights.sum(axis=1), rtol=1e-12)
    np.testing.assert_allclose(
        summary.pdp_curve().y, np.sum(ice * weights, axis=1) / weights.sum(axis=1), rtol=1e-12
    )


# ---------------------------------------------------------------------------
# Cyclic kernel (month feature)
# ---------------------------------------------------------------------------


def test_cyclic_month_kernel_uses_the_shortest_distance_modulo_the_period() -> None:
    rng = RandomGenerator(5).numpy
    month = rng.integers(1, 13, size=240).astype(float)
    dataset = pd.DataFrame({"month": month, "temp": rng.normal(15.0, 5.0, 240)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        angle = 2.0 * np.pi * frame["month"].to_numpy(float) / 12.0
        return np.cos(angle) * frame["temp"].to_numpy(float)

    grid = np.arange(1.0, 13.0)
    configuration = NumericalFeatureConfiguration("month", grid)
    summary = _summary(dataset, configuration, "kernel", model, periods={"month": 12})

    difference = np.abs(grid[:, None] - month[None, :]) % 12.0
    wrapped = np.minimum(difference, 12.0 - difference)
    width = _silverman(month.reshape(-1, 1), 1)[0]
    weights = np.exp(-0.5 * (wrapped / width) ** 2) / (np.sqrt(2.0 * np.pi) * width)
    ice = _ice_matrix(model, dataset, "month", grid)
    np.testing.assert_allclose(
        summary.pdp_curve().y, np.sum(ice * weights, axis=1) / weights.sum(axis=1), rtol=1e-12
    )
    np.testing.assert_allclose(summary.normalization_factor(), weights.sum(axis=1), rtol=1e-12)

    kernel = LocalityConfiguration.from_kernel(
        dataset, [configuration], periods={"month": 12}
    ).locality
    december_january = kernel.locality(np.array([12.0]), np.array([1.0]))
    january_february = kernel.locality(np.array([1.0]), np.array([2.0]))
    assert december_january == pytest.approx(january_february, rel=1e-14)
