"""Models of the real-data figures: Random Forest, MLP and kNN, as published.

Every model is trained on the training part of its split and scored on the
test part, which the explanations use. The Random Forests pick
``n_estimators`` and ``max_depth`` by a 5-fold cross-validated grid search on
the training part; the MLP and kNN models report their 5-fold cross-validated
score. In ``fast`` mode the Random Forests use fixed hyperparameters, the MLPs
train for fewer iterations and no cross-validation runs.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from numpy import ndarray
from pandas import DataFrame
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from apps.paper.datasets import ISLANDS, Split, encode_islands, random_state
from apps.paper.settings import (
    BIKES_CV_FOLDS,
    BIKES_MODEL_FEATURES,
    BIKES_RF_GRID,
    FAST_BIKES_RF_PARAMS,
    FAST_MLP_MAX_ITER,
    FAST_PENGUINS_RF_PARAMS,
    KNN_NEIGHBORS,
    MLP_ALPHA,
    MLP_HIDDEN,
    MLP_MAX_ITER,
    PENGUINS_CV_FOLDS,
    PENGUINS_RF_GRID,
)
from fgx.mathing.randoming import RandomGenerator

MODEL_KINDS: tuple[str, ...] = ("random_forest", "mlp", "knn")
"""Model kinds of the real-data figures."""

ModelReport = dict[str, Any]
"""Scores and selected hyperparameters of a fitted model, for the log."""


def fit_penguins_model(
    kind: str, split: Split, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> tuple[Any, ModelReport]:
    """Train a penguins classifier on the training part and score it on the test part.

    The model receives the features with ``island`` encoded by
    :func:`~apps.paper.datasets.encode_islands`. The MLP and kNN models also
    standardize the numerical columns and one-hot encode ``island``.

    Args:
        kind: ``"random_forest"``, ``"mlp"`` or ``"knn"``.
        split: The penguins split of :func:`~apps.paper.datasets.penguins_split`.
        fast: Fixed Random Forest hyperparameters, fewer MLP iterations and
            no cross-validation.
        rng: Random source of the folds and the models (see
            :func:`~apps.paper.datasets.random_state`).

    Returns:
        The fitted classifier (with ``predict_proba`` and ``classes_``) and
        its report: test accuracy, cross-validated accuracy (``None`` in fast
        mode) and, for the Random Forest, the selected hyperparameters.

    Raises:
        ValueError: If ``kind`` is not a model kind.
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    _validate_kind(kind)
    seed = random_state(rng)
    folds = StratifiedKFold(n_splits=PENGUINS_CV_FOLDS, shuffle=True, random_state=seed)
    x_train, x_test, y_train, y_test = split
    numeric = [column for column in x_train.columns if column != "island"]
    estimator: Any
    if kind == "random_forest":
        estimator = _random_forest(
            RandomForestClassifier(random_state=seed),
            PENGUINS_RF_GRID,
            FAST_PENGUINS_RF_PARAMS,
            folds=folds,
            scoring="accuracy",
            fast=fast,
        )
    elif kind == "mlp":
        estimator = make_pipeline(
            _penguins_inputs(numeric),
            MLPClassifier(
                hidden_layer_sizes=MLP_HIDDEN,
                alpha=MLP_ALPHA,
                max_iter=FAST_MLP_MAX_ITER if fast else MLP_MAX_ITER,
                random_state=seed,
            ),
        )
    else:
        estimator = make_pipeline(
            _penguins_inputs(numeric), KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS)
        )
    model, report = _fit(estimator, encode_islands(x_train), y_train, folds=folds, fast=fast)
    report["test_accuracy"] = float(accuracy_score(y_test, model.predict(encode_islands(x_test))))
    return model, report


def fit_bikes_model(
    kind: str, split: Split, *, fast: bool = False, rng: RandomGenerator | int | None = None
) -> tuple[Any, ModelReport]:
    """Train a bike-sharing regressor on the training part and score it on the test part.

    The MLP and kNN models standardize the inputs and the target.

    Args:
        kind: ``"random_forest"``, ``"mlp"`` or ``"knn"``.
        split: The bike-sharing split of :func:`~apps.paper.datasets.bikes_split`.
        fast: Fixed Random Forest hyperparameters, fewer MLP iterations and
            no cross-validation.
        rng: Random source of the folds and the models (see
            :func:`~apps.paper.datasets.random_state`).

    Returns:
        The fitted regressor and its report: test R^2, cross-validated R^2
        (``None`` in fast mode) and, for the Random Forest, the selected
        hyperparameters.

    Raises:
        ValueError: If ``kind`` is not a model kind.
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """
    _validate_kind(kind)
    seed = random_state(rng)
    folds = KFold(n_splits=BIKES_CV_FOLDS, shuffle=True, random_state=seed)
    estimator: Any
    if kind == "random_forest":
        estimator = _random_forest(
            RandomForestRegressor(random_state=seed),
            BIKES_RF_GRID,
            FAST_BIKES_RF_PARAMS,
            folds=folds,
            scoring="r2",
            fast=fast,
        )
    elif kind == "mlp":
        estimator = _scaled_regressor(
            MLPRegressor(
                hidden_layer_sizes=MLP_HIDDEN,
                alpha=MLP_ALPHA,
                max_iter=FAST_MLP_MAX_ITER if fast else MLP_MAX_ITER,
                random_state=seed,
            )
        )
    else:
        estimator = _scaled_regressor(KNeighborsRegressor(n_neighbors=KNN_NEIGHBORS))
    x_train, x_test, y_train, y_test = split
    model, report = _fit(estimator, x_train, y_train, folds=folds, fast=fast)
    report["test_r2"] = float(r2_score(y_test, model.predict(x_test)))
    return model, report


def penguins_predictor(model: Any) -> Callable[[DataFrame | ndarray], ndarray]:
    """Return the class probabilities of ``model`` for penguins with island names.

    The explanations keep the ``island`` names, so ``island`` is a
    categorical feature for fgx; the model sees the encoded islands.

    Args:
        model: A classifier of :func:`fit_penguins_model`.

    Returns:
        A callable from the penguins features to the ``(n, 3)`` probabilities.
    """
    columns = list(model.feature_names_in_)

    def predict(features: DataFrame | ndarray) -> ndarray:
        result: ndarray = model.predict_proba(encode_islands(_as_frame(features, columns)))
        return result

    return predict


def bikes_predictor(model: Any) -> Callable[[DataFrame | ndarray], ndarray]:
    """Return the predicted rentals of ``model`` on its input columns.

    Args:
        model: A regressor of :func:`fit_bikes_model`.

    Returns:
        A callable from the bike-sharing features to the ``(n,)`` predictions.
    """
    columns = list(BIKES_MODEL_FEATURES)

    def predict(features: DataFrame | ndarray) -> ndarray:
        result: ndarray = model.predict(_as_frame(features, columns))
        return result

    return predict


def _as_frame(features: DataFrame | ndarray, columns: list[str]) -> DataFrame:
    """Return the model input columns of ``features``, in the training order."""
    if isinstance(features, DataFrame):
        return features[columns]
    return DataFrame(features, columns=columns)


def _validate_kind(kind: str) -> None:
    """Raise when ``kind`` is not a model kind."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model kind {kind!r}; choose one of {MODEL_KINDS}")


def _random_forest(
    forest: BaseEstimator,
    grid: dict[str, Any],
    fixed: dict[str, int],
    *,
    folds: KFold | StratifiedKFold,
    scoring: str,
    fast: bool,
) -> BaseEstimator:
    """Return the forest with fixed hyperparameters, or its grid search."""
    if fast:
        return forest.set_params(**fixed)
    return GridSearchCV(forest, grid, cv=folds, scoring=scoring, n_jobs=-1, refit=True)


def _fit(
    estimator: Any, x_train: DataFrame, y_train: Any, *, folds: Any, fast: bool
) -> tuple[Any, ModelReport]:
    """Fit ``estimator`` (unwrapping a grid search) and report its cross-validated score."""
    report: ModelReport = {"cv_score": None}
    with warnings.catch_warnings():
        if fast:
            # Fast mode trains the MLPs for fewer iterations on purpose.
            warnings.simplefilter("ignore", ConvergenceWarning)
        if isinstance(estimator, GridSearchCV):
            estimator.fit(x_train, y_train)
            report.update(estimator.best_params_)
            report["cv_score"] = float(estimator.best_score_)
            return estimator.best_estimator_, report
        if not fast:
            scores = cross_val_score(estimator, x_train, y_train, cv=folds)
            report["cv_score"] = float(scores.mean())
        estimator.fit(x_train, y_train)
    return estimator, report


def _penguins_inputs(numeric: list[str]) -> ColumnTransformer:
    """Standardize the ``numeric`` penguins columns and one-hot encode the island code."""
    island_codes = [float(code) for code in range(len(ISLANDS))]
    island = OneHotEncoder(categories=[island_codes], handle_unknown="ignore")
    return ColumnTransformer(
        [("numeric", StandardScaler(), numeric), ("island", island, ["island"])]
    )


def _scaled_regressor(estimator: BaseEstimator) -> TransformedTargetRegressor:
    """Standardize the bike-sharing inputs and the target around ``estimator``."""
    pipeline: Pipeline = make_pipeline(StandardScaler(), estimator)
    return TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
