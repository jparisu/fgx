"""Named scikit-learn model presets shared by the CLI, the web app and the pipelines.

Each preset maps a short name to a scikit-learn regressor and classifier with
sensible defaults. Every default can be overridden by keyword. Presets whose
estimator is random receive an integer ``random_state``, which
:class:`~fgx.datasetting.modeling.SklearnModelBuilder` derives from fgx's
:class:`~fgx.mathing.randoming.RandomGenerator`.

======================  =============================  ==============================  =====
preset                  regression                     classification                  scale
======================  =============================  ==============================  =====
``random_forest``       RandomForestRegressor          RandomForestClassifier          no
``gradient_boosting``   GradientBoostingRegressor      GradientBoostingClassifier      no
``knn``                 KNeighborsRegressor            KNeighborsClassifier            yes
``mlp``                 MLPRegressor                   MLPClassifier                   yes
``linear``              Ridge                          LogisticRegression              yes
======================  =============================  ==============================  =====

"scale" is whether numeric inputs are standardized by default. The ``mlp``
regressor also standardizes the target by default, which its training needs
on targets such as daily bike counts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

_PROBLEM_TYPES = ("classification", "regression")


@dataclass(frozen=True)
class _Preset:
    """Estimator classes and defaults of one preset."""

    regressor: type[Any]
    classifier: type[Any]
    regression_defaults: Mapping[str, Any] = field(default_factory=dict)
    classification_defaults: Mapping[str, Any] = field(default_factory=dict)
    random: bool = True
    scale_numeric: bool = False
    scale_target: bool = False


_PRESETS: dict[str, _Preset] = {
    "random_forest": _Preset(
        regressor=RandomForestRegressor,
        classifier=RandomForestClassifier,
        regression_defaults={"n_estimators": 100},
        classification_defaults={"n_estimators": 100},
    ),
    "gradient_boosting": _Preset(
        regressor=GradientBoostingRegressor,
        classifier=GradientBoostingClassifier,
        regression_defaults={"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
        classification_defaults={"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
    ),
    "knn": _Preset(
        regressor=KNeighborsRegressor,
        classifier=KNeighborsClassifier,
        regression_defaults={"n_neighbors": 10},
        classification_defaults={"n_neighbors": 10},
        random=False,
        scale_numeric=True,
    ),
    "mlp": _Preset(
        regressor=MLPRegressor,
        classifier=MLPClassifier,
        regression_defaults={"hidden_layer_sizes": (64, 32), "alpha": 1.0, "max_iter": 2000},
        classification_defaults={"hidden_layer_sizes": (64, 32), "alpha": 1.0, "max_iter": 2000},
        scale_numeric=True,
        scale_target=True,
    ),
    "linear": _Preset(
        regressor=Ridge,
        classifier=LogisticRegression,
        regression_defaults={"alpha": 1.0},
        classification_defaults={"max_iter": 1000},
        scale_numeric=True,
    ),
}

MODEL_PRESETS: tuple[str, ...] = tuple(_PRESETS)
"""Names of the available presets."""


def default_hyperparameters(preset: str, problem_type: str) -> dict[str, Any]:
    """Return the default hyperparameters of a preset.

    Args:
        preset: One of :data:`MODEL_PRESETS`.
        problem_type: ``"classification"`` or ``"regression"``.

    Returns:
        A new dictionary with the defaults (``random_state`` is not included).

    Raises:
        ValueError: If ``preset`` or ``problem_type`` is unknown.
    """
    spec = _preset(preset)
    _check_problem_type(problem_type)
    defaults = (
        spec.classification_defaults
        if problem_type == "classification"
        else spec.regression_defaults
    )
    return dict(defaults)


def scales_numeric_by_default(preset: str) -> bool:
    """Return whether a preset standardizes numeric inputs by default.

    Args:
        preset: One of :data:`MODEL_PRESETS`.

    Returns:
        ``True`` for the distance- and gradient-based presets.

    Raises:
        ValueError: If ``preset`` is unknown.
    """
    return _preset(preset).scale_numeric


def scales_target_by_default(preset: str, problem_type: str) -> bool:
    """Return whether a preset standardizes the regression target by default.

    Args:
        preset: One of :data:`MODEL_PRESETS`.
        problem_type: ``"classification"`` or ``"regression"``.

    Returns:
        ``True`` only for regression presets that need it (``mlp``).

    Raises:
        ValueError: If ``preset`` or ``problem_type`` is unknown.
    """
    _check_problem_type(problem_type)
    return problem_type == "regression" and _preset(preset).scale_target


def build_estimator(
    preset: str,
    problem_type: str,
    *,
    random_state: int | None = None,
    **hyperparameters: Any,
) -> Any:
    """Build an unfitted scikit-learn estimator from a preset.

    Args:
        preset: One of :data:`MODEL_PRESETS`.
        problem_type: ``"classification"`` or ``"regression"``.
        random_state: Seed passed to random estimators; ignored by the
            deterministic ones (``knn``).
        **hyperparameters: Values that override the preset defaults.

    Returns:
        The estimator.

    Raises:
        ValueError: If ``preset`` or ``problem_type`` is unknown, or a
            hyperparameter is not accepted by the estimator.
    """
    spec = _preset(preset)
    params = default_hyperparameters(preset, problem_type)
    estimator_class = spec.classifier if problem_type == "classification" else spec.regressor

    valid = set(estimator_class().get_params(deep=False))
    unknown = sorted(set(hyperparameters) - valid)
    if unknown:
        raise ValueError(
            f"{estimator_class.__name__} does not accept the hyperparameters {unknown}; "
            f"valid names are {sorted(valid)}"
        )
    params.update(hyperparameters)
    if spec.random:
        params["random_state"] = random_state
    return estimator_class(**params)


def _preset(preset: str) -> _Preset:
    """Return the specification of a preset.

    Args:
        preset: Preset name.

    Returns:
        The preset specification.

    Raises:
        ValueError: If the name is unknown.
    """
    if preset not in _PRESETS:
        raise ValueError(f"Unknown model preset '{preset}': choose one of {MODEL_PRESETS}")
    return _PRESETS[preset]


def _check_problem_type(problem_type: str) -> None:
    """Validate a problem type.

    Args:
        problem_type: Value to check.

    Raises:
        ValueError: If it is not ``"classification"`` or ``"regression"``.
    """
    if problem_type not in _PROBLEM_TYPES:
        raise ValueError("problem_type must be 'classification' or 'regression'")
