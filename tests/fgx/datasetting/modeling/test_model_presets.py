from __future__ import annotations

import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor

from fgx.datasetting.modeling import MODEL_PRESETS, default_hyperparameters
from fgx.datasetting.modeling.model_presets import (
    build_estimator,
    scales_numeric_by_default,
    scales_target_by_default,
)

# --- sweet path ---


def test_presets_cover_the_documented_models() -> None:
    assert MODEL_PRESETS == ("random_forest", "gradient_boosting", "knn", "mlp", "linear")


@pytest.mark.parametrize("preset", MODEL_PRESETS)
@pytest.mark.parametrize("problem_type", ["classification", "regression"])
def test_every_preset_builds_an_estimator_with_its_defaults(preset: str, problem_type: str) -> None:
    estimator = build_estimator(preset, problem_type, random_state=3)
    params = estimator.get_params()

    for name, value in default_hyperparameters(preset, problem_type).items():
        assert params[name] == value
    if "random_state" in params and preset != "knn":
        assert params["random_state"] == 3


def test_linear_preset_maps_to_ridge_and_logistic_regression() -> None:
    assert isinstance(build_estimator("linear", "regression"), Ridge)
    assert isinstance(build_estimator("linear", "classification"), LogisticRegression)


def test_build_estimator_overrides_defaults() -> None:
    estimator = build_estimator(
        "random_forest", "regression", random_state=1, n_estimators=7, max_depth=2
    )

    assert isinstance(estimator, RandomForestRegressor)
    assert (estimator.n_estimators, estimator.max_depth) == (7, 2)


def test_random_state_is_set_on_random_presets() -> None:
    estimator = build_estimator("random_forest", "classification", random_state=0)

    assert isinstance(estimator, RandomForestClassifier)
    assert estimator.random_state == 0


def test_scaling_defaults() -> None:
    assert [scales_numeric_by_default(name) for name in MODEL_PRESETS] == [
        False,
        False,
        True,
        True,
        True,
    ]
    assert scales_target_by_default("mlp", "regression")
    assert not scales_target_by_default("mlp", "classification")
    assert not scales_target_by_default("random_forest", "regression")


# --- edge cases ---


def test_deterministic_preset_ignores_random_state() -> None:
    estimator = build_estimator("knn", "classification", random_state=5)

    assert isinstance(estimator, KNeighborsClassifier)
    assert "random_state" not in estimator.get_params()


def test_default_hyperparameters_returns_a_copy() -> None:
    defaults = default_hyperparameters("mlp", "regression")
    defaults["alpha"] = 99.0

    assert default_hyperparameters("mlp", "regression")["alpha"] == 1.0
    assert isinstance(build_estimator("mlp", "regression"), MLPRegressor)


# --- error cases ---


def test_unknown_preset_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model preset"):
        build_estimator("svm", "regression")
    with pytest.raises(ValueError, match="Unknown model preset"):
        scales_numeric_by_default("svm")


def test_unknown_problem_type_raises() -> None:
    with pytest.raises(ValueError, match="problem_type"):
        default_hyperparameters("knn", "ranking")


def test_unknown_hyperparameter_raises_with_valid_names() -> None:
    with pytest.raises(ValueError, match="n_trees"):
        build_estimator("random_forest", "regression", n_trees=10)
