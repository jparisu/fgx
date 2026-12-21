from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.configuring.localiting import LocalityConfiguration, default_localities
from fgx.coring.ExplanationContext import ExplanationContext
from fgx.coring.FGXplanation import FGXplanation
from fgx.mathing.localiting import Locality


class FirstArgumentLocality(Locality):
    """Asymmetric locality: the first coordinate of the first argument."""

    def locality(self, point1: np.ndarray, point2: np.ndarray) -> float:
        return float(np.asarray(point1).reshape(-1)[0])

    def max_locality(self) -> float:
        return 1.0


def _explanation_context() -> ExplanationContext:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 5.0]})
    configuration = ExplanationConfiguration(
        base_configuration=RegressionBaseConfiguration(
            model=lambda X: X["x"].to_numpy(dtype=float) + X["y"].to_numpy(dtype=float),
            dataset=dataset,
        ),
        feature_configurations=[
            NumericalFeatureConfiguration("x", np.array([0.0, 1.0])),
        ],
    )
    return ExplanationContext(configuration)


def _context(
    dataset: pd.DataFrame, features: list[NumericalFeatureConfiguration], **kwargs: object
):
    base = RegressionBaseConfiguration(model=lambda X: np.zeros(len(X)), dataset=dataset)
    return ExplanationContext(ExplanationConfiguration(base, features, **kwargs))  # type: ignore[arg-type]


def _rng_dataset(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame({"a": rng.normal(0.0, 1.0, n), "c": rng.normal(5.0, 3.0, n)})


def test_construction_rejects_other_configurations() -> None:
    with pytest.raises(TypeError, match="ExplanationConfiguration"):
        ExplanationContext("configuration")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# predictions
# ---------------------------------------------------------------------------


def test_predictions_are_computed_once() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "y": [1.0, 2.0]})
    call_count = 0

    def model(X: pd.DataFrame) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return X["x"].to_numpy(dtype=float) + X["y"].to_numpy(dtype=float)

    context = ExplanationContext(
        ExplanationConfiguration(
            RegressionBaseConfiguration(model=model, dataset=dataset),
            [NumericalFeatureConfiguration("x", np.array([0.0, 1.0]))],
        )
    )

    first = context.predictions()
    context.generate("kernel")
    context.generate("uniform")

    assert context.predictions() is first
    assert call_count == 1


def test_predictions_share_the_configuration_grid() -> None:
    context = _explanation_context()

    predictions = context.predictions()

    assert predictions.grid() is context.configuration.get_grid()
    assert predictions[1, 0] == {"target": 2.0}


def test_predictions_without_studied_features_edge_case() -> None:
    dataset = pd.DataFrame({"x": [2.0, 3.0]})
    context = ExplanationContext(
        ExplanationConfiguration(
            RegressionBaseConfiguration(model=lambda X: X["x"].to_numpy(float), dataset=dataset)
        )
    )

    predictions = context.predictions()

    assert predictions.shape() == (2,)
    assert predictions[1] == {"target": 3.0}


def test_predictions_propagate_model_shape_errors() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0]})
    context = ExplanationContext(
        ExplanationConfiguration(
            RegressionBaseConfiguration(model=lambda X: np.zeros((len(X), 2)), dataset=dataset),
            [NumericalFeatureConfiguration("x", np.array([0.0]))],
        )
    )

    with pytest.raises(ValueError, match="columns"):
        context.predictions()


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["uniform", "marginal", "kernel"])
def test_weights_match_pairwise_localities_on_studied_features(name: str) -> None:
    dataset = _rng_dataset(25).assign(label="text")
    context = _context(
        dataset, [NumericalFeatureConfiguration.from_default(dataset, "a", n_points=40)]
    )
    locality = context.configuration.locality(name).locality
    grid_points = context.configuration.grid_points().reshape(-1, 1)
    reference = context.configuration.reference_points()
    expected = np.array(
        [[locality.locality(row, point) for row in reference] for point in grid_points]
    )

    weights = context.weights(name)

    np.testing.assert_allclose(weights._values, expected, rtol=1e-12, atol=0.0)


def test_weights_of_two_features_match_the_pairwise_loop_and_are_cached() -> None:
    dataset = _rng_dataset(30)
    context = _context(
        dataset,
        [
            NumericalFeatureConfiguration("a", np.linspace(-1.0, 1.0, 4)),
            NumericalFeatureConfiguration("c", np.linspace(0.0, 9.0, 3)),
        ],
    )
    kernel = context.configuration.locality("kernel").locality
    points = context.configuration.grid_points()
    reference = context.configuration.reference_points()

    weights = context.weights("kernel")

    assert weights.shape() == (4, 3, 30)
    assert weights.grid() is context.configuration.get_grid()
    assert context.weights("kernel") is weights
    for i in range(4):
        for j in range(3):
            expected = [kernel.locality(row, points[i, j]) for row in reference]
            np.testing.assert_allclose(weights._values[i, j], expected, rtol=1e-12)


def test_weights_with_more_grid_points_than_instances_edge_case() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 3.0]})
    context = _context(dataset, [NumericalFeatureConfiguration("x", np.linspace(0.0, 3.0, 50))])
    kernel = context.configuration.locality("kernel").locality
    reference = context.configuration.reference_points()

    weights = context.weights("kernel")._values

    expected = np.array(
        [
            [kernel.locality(row, point) for row in reference]
            for point in context.configuration.grid_points()
        ]
    )
    np.testing.assert_allclose(weights, expected, rtol=1e-12)


def test_weights_keep_instance_first_order_for_custom_localities() -> None:
    dataset = pd.DataFrame({"x": [10.0, 20.0, 30.0]})
    features = [NumericalFeatureConfiguration("x", np.array([1.0, 2.0]))]
    custom = LocalityConfiguration(["x"], FirstArgumentLocality())

    context = _context(dataset, features, locality_configurations={"first": custom})

    np.testing.assert_array_equal(
        context.weights("first")._values, [[10.0, 20.0, 30.0], [10.0, 20.0, 30.0]]
    )


def test_marginal_weights_are_binary() -> None:
    dataset = pd.DataFrame({"x": np.linspace(0.0, 10.0, 12), "y": np.linspace(0.0, 5.0, 12)})
    context = _context(dataset, [NumericalFeatureConfiguration("x", np.linspace(0.0, 10.0, 20))])

    values = np.asarray(context.weights("marginal")._values)

    assert set(np.unique(values).tolist()) <= {0.0, 1.0}
    assert values.min() == 0.0 and values.max() == 1.0


def test_weights_without_studied_features_are_one_edge_case() -> None:
    context = _context(pd.DataFrame({"x": [0.0, 1.0]}), [])

    np.testing.assert_array_equal(context.weights("kernel")._values, [1.0, 1.0])


def test_weights_reject_unknown_names() -> None:
    with pytest.raises(KeyError, match="localities"):
        _explanation_context().weights("missing")


def test_weights_reject_missing_values_without_default_localities() -> None:
    dataset = pd.DataFrame({"x": [0.0, np.nan], "y": [1.0, 3.0]})
    features = [NumericalFeatureConfiguration("x", np.array([0.0]))]
    localities = default_localities(pd.DataFrame({"x": [0.0, 1.0]}), features)

    context = _context(dataset, features, locality_configurations=localities)

    with pytest.raises(ValueError, match="'x'"):
        context.weights("kernel")


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("locality_name", ["marginal", "kernel", "uniform"])
def test_generate_supports_each_default_locality(locality_name: str) -> None:
    explanation_context = _explanation_context()

    explanation = explanation_context.generate(locality_name)

    assert isinstance(explanation, FGXplanation)
    assert explanation.predictions.shape() == explanation.weights.shape()
    assert explanation.predictions.grid() is explanation.weights.grid()


def test_generate_pairs_predictions_with_studied_feature_kernel_weights() -> None:
    explanation_context = _explanation_context()
    kernel = explanation_context.configuration.locality("kernel").locality

    explanation = explanation_context.generate("kernel")

    assert explanation.predictions[1, 2] == {"target": 6.0}
    assert explanation.weights[1, 2] == pytest.approx(
        kernel.locality(np.array([2.0]), np.array([1.0]))
    )


def test_generate_explains_a_dataset_with_string_columns() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "city": ["A", "B", "A"]})
    configuration = ExplanationConfiguration(
        RegressionBaseConfiguration(
            model=lambda X: X["x"].to_numpy(float) + (X["city"] == "B").to_numpy(float),
            dataset=dataset,
        ),
        [NumericalFeatureConfiguration("x", np.array([0.0, 2.0]))],
    )

    explanation = ExplanationContext(configuration).generate("kernel")

    assert explanation.predictions[1, 1] == {"target": 3.0}


def test_generate_with_no_studied_feature_uses_unit_weights_edge_case() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0]})
    configuration = ExplanationConfiguration(
        RegressionBaseConfiguration(model=lambda X: X["x"].to_numpy(float), dataset=dataset)
    )

    explanation = ExplanationContext(configuration).generate("kernel")

    np.testing.assert_array_equal(explanation.weights._values, [1.0, 1.0])


def test_generate_rejects_unknown_locality_names() -> None:
    with pytest.raises(KeyError):
        _explanation_context().generate("missing")
