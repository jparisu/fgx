"""Tests of the paper's synthetic datasets and closed-form toy models (Section 2)."""

from __future__ import annotations

import warnings
from math import pi

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

from fgx.datasetting import synthetic_scenarios as synthetic
from fgx.mathing.randoming import RandomGenerator, set_seed

# --- paper constants ---


def test_defaults_follow_the_paper_text() -> None:
    assert synthetic.SCENARIOS == ("uniform", "non_uniform_x2", "non_uniform_x1", "correlation")
    assert synthetic.DEFAULT_N == 500
    assert synthetic.DEFAULT_SIGMA == pytest.approx(2.0 * pi / 5.0)
    assert synthetic.DEFAULT_HALF_WIDTH == pytest.approx(pi / 2.0)
    assert synthetic.DOMAIN == (-pi, pi)


# --- sample_scenario: sweet path ---


@pytest.mark.parametrize("scenario", synthetic.SCENARIOS)
def test_every_scenario_has_500_points_in_the_domain(scenario: str) -> None:
    frame = synthetic.sample_scenario(scenario, rng=0)

    assert list(frame.columns) == ["x1", "x2"]
    assert frame.shape == (500, 2)
    assert frame.to_numpy().min() >= -pi
    assert frame.to_numpy().max() <= pi


def test_uniform_scenario_matches_plain_reference_draws() -> None:
    reference = RandomGenerator(3)
    expected_x1 = reference.uniform(-pi, pi, 200)
    expected_x2 = reference.uniform(-pi, pi, 200)

    frame = synthetic.sample_scenario("uniform", 200, rng=3)

    np.testing.assert_array_equal(frame["x1"].to_numpy(), expected_x1)
    np.testing.assert_array_equal(frame["x2"].to_numpy(), expected_x2)


def _redrawn_normal(seed_draws: np.random.Generator, sigma: float, n: int) -> np.ndarray:
    """Independent reference: batches of ``n`` normal draws, keeping the in-domain ones."""
    kept: list[float] = []
    while len(kept) < n:
        batch = seed_draws.normal(0.0, sigma, size=n)
        kept.extend(batch[(batch >= -pi) & (batch <= pi)].tolist())
    return np.asarray(kept[:n])


def test_non_uniform_scenarios_redraw_truncated_normal_with_paper_sigma() -> None:
    reference = np.random.Generator(np.random.PCG64(4))
    expected_x1 = reference.uniform(-pi, pi, 300)
    expected_x2 = _redrawn_normal(reference, 2.0 * pi / 5.0, 300)

    frame = synthetic.sample_scenario("non_uniform_x2", 300, rng=4)

    np.testing.assert_array_equal(frame["x1"].to_numpy(), expected_x1)
    np.testing.assert_array_equal(frame["x2"].to_numpy(), expected_x2)


def test_non_uniform_x1_draws_the_truncated_normal_first() -> None:
    reference = np.random.Generator(np.random.PCG64(7))
    expected_x1 = _redrawn_normal(reference, pi / 2.0, 250)
    expected_x2 = reference.uniform(-pi, pi, 250)

    frame = synthetic.sample_scenario("non_uniform_x1", 250, sigma=pi / 2.0, rng=7)

    np.testing.assert_array_equal(frame["x1"].to_numpy(), expected_x1)
    np.testing.assert_array_equal(frame["x2"].to_numpy(), expected_x2)


def test_paper_sequence_gives_the_published_point_clouds() -> None:
    # The four datasets of the paper's figures: one generator, seed 2, in this order.
    generator = RandomGenerator(2)
    frames = {
        "uniform": synthetic.sample_scenario("uniform", 500, rng=generator),
        "non_uniform_x2": synthetic.sample_scenario(
            "non_uniform_x2", 500, sigma=2.0 * pi / 5.0, rng=generator
        ),
        "non_uniform_x1": synthetic.sample_scenario(
            "non_uniform_x1", 500, sigma=pi / 2.0, rng=generator
        ),
        "correlation": synthetic.sample_scenario("correlation", 500, rng=generator),
    }
    published = {
        "uniform": (
            [-1.497835135494595, -1.266117486966939],
            -17.74890221374028,
            31.388093186082514,
        ),
        "non_uniform_x2": (
            [1.9933660509347595, -0.42303233604629487],
            60.87110158544783,
            -33.642717918726305,
        ),
        "non_uniform_x1": (
            [0.532762654015643, -0.47020348138461215],
            10.347408254099633,
            -23.83235906896404,
        ),
        "correlation": (
            [-1.483206008820203, -2.5693553863625462],
            64.71294618178261,
            47.23778356934541,
        ),
    }
    for name, (first_x1, sum_x1, sum_x2) in published.items():
        frame = frames[name]
        # The last bit of a float may differ between platforms and NumPy builds.
        assert frame["x1"].to_numpy()[:2].tolist() == pytest.approx(first_x1, abs=1e-12)
        assert float(frame["x1"].sum()) == pytest.approx(sum_x1, abs=1e-9)
        assert float(frame["x2"].sum()) == pytest.approx(sum_x2, abs=1e-9)


def test_non_uniform_scenario_rejects_a_sigma_with_no_mass_in_the_domain() -> None:
    with pytest.raises(ValueError, match="too large"):
        synthetic.sample_scenario("non_uniform_x2", 10, sigma=1e6, rng=0)


def test_truncated_normal_spread_matches_scipy_truncnorm() -> None:
    sigma = 2.0 * pi / 5.0
    frame = synthetic.sample_scenario("non_uniform_x1", 20_000, rng=5)
    expected = stats.truncnorm(-pi / sigma, pi / sigma, loc=0.0, scale=sigma)

    x1 = frame["x1"].to_numpy()
    assert x1.std(ddof=1) == pytest.approx(expected.std(), rel=0.03)
    assert abs(x1.mean()) < 0.05
    # Redraw, not clipping: no probability mass piles up on the bounds.
    assert np.count_nonzero(np.abs(x1) >= pi - 1e-12) == 0
    assert stats.kstest(x1, expected.cdf).pvalue > 0.001


def test_sigma_parameter_reproduces_the_notebook_value() -> None:
    narrow = synthetic.sample_scenario("non_uniform_x1", 20_000, sigma=pi / 2.0, rng=6)
    expected = stats.truncnorm(-2.0, 2.0, loc=0.0, scale=pi / 2.0)

    assert narrow["x1"].std(ddof=1) == pytest.approx(expected.std(), rel=0.03)


def test_correlation_scenario_stays_in_the_paper_band() -> None:
    frame = synthetic.sample_scenario("correlation", 5_000, rng=7)
    x1 = frame["x1"].to_numpy()
    x2 = frame["x2"].to_numpy()
    low = np.maximum(-pi, x1 - pi / 2.0)
    high = np.minimum(pi, x1 + pi / 2.0)

    assert np.all(np.abs(x2 - x1) <= pi / 2.0)
    assert np.all((x2 >= low) & (x2 <= high))
    # Within its band, x2 is uniform.
    assert stats.kstest((x2 - low) / (high - low), "uniform").pvalue > 0.001
    assert np.corrcoef(x1, x2)[0, 1] > 0.8


def test_half_width_parameter_changes_the_band() -> None:
    frame = synthetic.sample_scenario("correlation", 2_000, half_width=0.25, rng=8)

    assert np.max(np.abs(frame["x2"] - frame["x1"])) <= 0.25


def test_same_seed_gives_same_x1_in_uniform_based_scenarios() -> None:
    uniform = synthetic.sample_scenario("uniform", 100, rng=9)
    band = synthetic.sample_scenario("correlation", 100, rng=9)

    np.testing.assert_array_equal(uniform["x1"].to_numpy(), band["x1"].to_numpy())


def test_default_rng_is_reproducible_after_set_seed() -> None:
    set_seed(77)
    first = synthetic.sample_scenario("non_uniform_x2", 50)
    set_seed(77)
    second = synthetic.sample_scenario("non_uniform_x2", 50)
    set_seed(42)

    pd.testing.assert_frame_equal(first, second)


# --- sample_scenario: edge cases ---


def test_single_point_dataset() -> None:
    frame = synthetic.sample_scenario("correlation", 1, rng=0)

    assert frame.shape == (1, 2)


def test_numpy_integer_n_is_accepted() -> None:
    assert synthetic.sample_scenario("uniform", np.int64(3), rng=0).shape == (3, 2)


# --- sample_scenario: error cases ---


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scenario": "gaussian"}, "scenario"),
        ({"n": 0}, "n must"),
        ({"n": True}, "n must"),
        ({"n": 2.5}, "n must"),
        ({"sigma": 0.0}, "sigma"),
        ({"sigma": float("nan")}, "sigma"),
        ({"half_width": -1.0}, "half_width"),
        ({"half_width": float("inf")}, "half_width"),
    ],
)
def test_sample_scenario_rejects_invalid_arguments(kwargs: dict[str, object], match: str) -> None:
    arguments: dict[str, object] = {"scenario": "uniform", "n": 10, "rng": 0}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=match):
        synthetic.sample_scenario(**arguments)  # type: ignore[arg-type]


def test_sample_scenario_rejects_numpy_generator_as_rng() -> None:
    with pytest.raises(TypeError, match="rng"):
        synthetic.sample_scenario("uniform", 5, rng=np.random.default_rng(0))  # type: ignore[arg-type]


# --- toy models: paper Eq. (4) and Eq. (9) ---


def test_toy_function_is_paper_eq_4() -> None:
    x1 = np.linspace(-pi, pi, 41)
    x2 = np.linspace(pi, -pi, 41)

    np.testing.assert_allclose(synthetic.toy_function(x1, x2), np.sin(x1) + x2)


def test_toy_regression_model_reads_columns_by_name_or_position() -> None:
    frame = pd.DataFrame({"x2": [0.5, -1.0], "x1": [0.0, pi / 2.0], "other": [9.0, 9.0]})
    expected = np.sin(frame["x1"].to_numpy()) + frame["x2"].to_numpy()

    np.testing.assert_allclose(synthetic.toy_regression_model(frame), expected)
    np.testing.assert_allclose(
        synthetic.toy_regression_model(frame[["x1", "x2"]].to_numpy()), expected
    )


def test_toy_classification_model_is_paper_eq_9() -> None:
    frame = synthetic.sample_scenario("uniform", 200, rng=1)
    g = np.sin(frame["x1"].to_numpy()) + frame["x2"].to_numpy()

    probabilities = synthetic.toy_classification_model(frame)

    assert probabilities.shape == (200, 2)
    np.testing.assert_allclose(probabilities[:, 1], 1.0 / (1.0 + np.exp(-g)))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_toy_labels_follow_the_sign_of_g() -> None:
    frame = pd.DataFrame({"x1": [0.0, 0.0, pi / 2.0], "x2": [0.1, -0.1, -1.0]})

    np.testing.assert_array_equal(synthetic.toy_labels(frame), [1, 0, 0])


def test_toy_labels_match_the_most_probable_class() -> None:
    frame = synthetic.sample_scenario("correlation", 300, rng=2)

    winners = np.argmax(synthetic.toy_classification_model(frame), axis=1)
    np.testing.assert_array_equal(synthetic.toy_labels(frame), winners)


def test_sigmoid_matches_scipy_and_never_overflows() -> None:
    z = np.array([-1000.0, -5.0, 0.0, 5.0, 1000.0])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = synthetic.sigmoid(z)

    np.testing.assert_allclose(values, expit(z))
    assert values[0] == 0.0 and values[-1] == 1.0


@pytest.mark.parametrize(
    "bad_input",
    [pd.DataFrame({"x1": [0.0]}), np.array([0.0, 1.0]), np.zeros((3, 1))],
)
def test_toy_models_reject_inputs_without_two_features(bad_input: object) -> None:
    with pytest.raises(ValueError, match="column"):
        synthetic.toy_regression_model(bad_input)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="column"):
        synthetic.toy_classification_model(bad_input)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="column"):
        synthetic.toy_labels(bad_input)  # type: ignore[arg-type]
