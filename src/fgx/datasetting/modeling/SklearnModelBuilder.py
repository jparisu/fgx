"""Scikit-learn estimator builder for datasetting pipelines."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy import ndarray
from pandas import DataFrame, Series
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from fgx.datasetting._shared import categorical_columns, is_categorical_column
from fgx.datasetting.modeling.model_presets import (
    build_estimator,
    scales_numeric_by_default,
    scales_target_by_default,
)
from fgx.datasetting.modeling.ModelBuilder import ModelBuilder
from fgx.mathing.randoming import RandomGenerator, resolve_rng

_PROBLEM_TYPES = {"classification", "regression"}
_ENCODINGS = ("onehot", "ordinal", "native")


class SklearnModelBuilder(ModelBuilder):
    """Fit sklearn estimators and expose prediction callables.

    The explained model always receives the raw feature columns, including
    text categories. When the training frame has categorical columns (text,
    category or boolean columns, plus ``categorical_features``) or
    ``scale_numeric`` is set, the estimator is fitted inside a
    :class:`sklearn.pipeline.Pipeline` whose first step one-hot encodes the
    categorical columns (``handle_unknown="ignore"``) and optionally
    standardizes the numeric ones. :meth:`model` returns that pipeline. With
    ``categorical_encoding="native"`` the categorical columns reach the
    estimator as they are, named in its ``categorical_features``.

    Args:
        estimator: Unfitted scikit-learn estimator (or any object with
            ``fit`` and ``predict``).
        prediction_method: Method used for predictions. ``None`` picks
            ``predict_proba`` for classifiers that have it and ``predict``
            otherwise.
        categorical_features: Extra columns to encode as categories even though
            they are numeric (for example integer-coded categories).
        scale_numeric: Standardize the numeric columns before the estimator.
        scale_target: Standardize the regression target around the estimator
            (:class:`sklearn.compose.TransformedTargetRegressor`).
        encode_categorical: Encode the categorical columns. ``None``
            encodes them unless ``estimator`` is already a
            :class:`~sklearn.pipeline.Pipeline`, which is assumed to do its
            own preprocessing.
        categorical_encoding: ``"onehot"`` (default): one 0/1 column per
            category. ``"ordinal"``: one integer code per category, ``0`` for
            the first, which suits tree models; unseen categories get ``-1``.
            ``"native"``: no encoding; the estimator splits on the categories
            itself, through its ``categorical_features`` parameter (the
            scikit-learn trees and forests; their classifiers only for two
            classes).
        category_order: Order of the categories of some columns, e.g.
            ``{"weather": ["GOOD", "MISTY", "BAD"]}``; it sets the ordinal
            codes (and the one-hot column order). Other columns use their
            sorted categories. Each order must hold every category of the
            training data.
        search: Hyperparameter grid, e.g. ``{"max_depth": [4, 8, None]}``,
            with the names of ``estimator``'s parameters. When given,
            :meth:`fit` runs a shuffled ``cv``-fold cross-validated grid search
            (stratified for classification) on the training data, with the
            preprocessing inside each fold, and keeps the best model refitted
            on all of it. :meth:`best_params` and :meth:`cv_score` report the
            result.
        cv: Number of folds of the search.
        scoring: Score of the search, any scikit-learn scoring name. ``None``
            uses the model's own score: R^2 for regression, accuracy for
            classification.
        n_jobs: Processes of the search (``-1``: all cores; ``None``: one).
        rng: Random source of the fold shuffling: a
            :class:`~fgx.mathing.randoming.RandomGenerator`, an integer seed,
            or ``None`` for the library default generator. Only drawn from
            when ``search`` is given.
    """

    def __init__(
        self,
        estimator: object,
        prediction_method: str | None = None,
        *,
        categorical_features: Sequence[str] | None = None,
        scale_numeric: bool = False,
        scale_target: bool = False,
        encode_categorical: bool | None = None,
        categorical_encoding: str = "onehot",
        category_order: Mapping[str, Sequence[Any]] | None = None,
        search: Mapping[str, Sequence[Any]] | None = None,
        cv: int = 5,
        scoring: str | None = None,
        n_jobs: int | None = None,
        rng: RandomGenerator | int | None = None,
    ) -> None:
        """Initialize the builder (see the class docstring).

        Raises:
            ValueError: If ``categorical_encoding`` is unknown, ``category_order``
                comes with ``"native"``, ``search`` names a parameter ``estimator`` does not
                have or gives no value for one, or ``cv`` is below 2.
            TypeError: If ``search`` is given for an estimator without
                ``get_params``, or ``rng`` is not a RandomGenerator, an
                integer or ``None``.
        """
        self._search = _validated_search(estimator, search, cv)
        self._cv = cv
        self._scoring = scoring
        self._n_jobs = n_jobs
        self._fold_seed = resolve_rng(rng).derive_seed() if self._search else None
        self._best_params: dict[str, Any] | None = None
        self._cv_score: float | None = None
        self._estimator = estimator
        self._prediction_method = prediction_method
        self._categorical_features = tuple(categorical_features or ())
        self._scale_numeric = scale_numeric
        self._scale_target = scale_target
        self._encode_categorical = encode_categorical
        if categorical_encoding not in _ENCODINGS:
            raise ValueError(
                f"categorical_encoding must be one of {_ENCODINGS}, got {categorical_encoding!r}"
            )
        if categorical_encoding == "native" and category_order:
            raise ValueError(
                "category_order sets the codes of the one-hot and ordinal encodings; "
                "native categories have no order"
            )
        self._categorical_encoding = categorical_encoding
        self._category_order = {
            str(column): list(order) for column, order in (category_order or {}).items()
        }
        self._expected_problem_type: str | None = None
        self._model: Any = None
        self._resolved_method: str | None = None

    @classmethod
    def from_preset(
        cls,
        preset: str,
        problem_type: str,
        *,
        rng: RandomGenerator | int | None = None,
        prediction_method: str | None = None,
        categorical_features: Sequence[str] | None = None,
        scale_numeric: bool | None = None,
        categorical_encoding: str = "onehot",
        category_order: Mapping[str, Sequence[Any]] | None = None,
        search: Mapping[str, Sequence[Any]] | None = None,
        cv: int = 5,
        scoring: str | None = None,
        n_jobs: int | None = None,
        **hyperparameters: Any,
    ) -> SklearnModelBuilder:
        """Build a builder around a named model preset.

        Presets: ``"random_forest"``, ``"gradient_boosting"``, ``"knn"``,
        ``"mlp"`` and ``"linear"`` (Ridge for regression, LogisticRegression
        for classification); see :mod:`fgx.datasetting.modeling.model_presets`
        for their defaults. The estimator ``random_state`` is drawn from
        ``rng`` with :meth:`~fgx.mathing.randoming.RandomGenerator.derive_seed`,
        unless ``random_state`` is given as a hyperparameter; with ``search``,
        the fold shuffling takes the next seed of ``rng``.

        Args:
            preset: Preset name.
            problem_type: ``"classification"`` or ``"regression"``; the
                builder can only be fitted for this problem type.
            rng: Random source: a :class:`~fgx.mathing.randoming.RandomGenerator`,
                an integer seed, or ``None`` for the library default generator.
            prediction_method: See the class docstring.
            categorical_features: See the class docstring.
            scale_numeric: Standardize numeric inputs. ``None`` uses the
                preset default (on for ``knn``, ``mlp`` and ``linear``).
            categorical_encoding: See the class docstring.
            category_order: See the class docstring.
            search: Hyperparameter grid searched by cross-validation (see the
                class docstring); it overrides the preset defaults and
                ``hyperparameters`` of the same name.
            cv: Number of folds of the search.
            scoring: Score of the search (see the class docstring).
            n_jobs: Processes of the search.
            **hyperparameters: Estimator parameters that override the preset
                defaults.

        Returns:
            An unfitted builder.

        Raises:
            ValueError: If the preset, the problem type, a hyperparameter or
                ``categorical_encoding`` is unknown, ``category_order`` is given
                with ``"native"``, or ``cv`` is below 2.
            TypeError: If ``rng`` is not a RandomGenerator, an integer or
                ``None``.
        """
        generator = resolve_rng(rng)
        if "random_state" in hyperparameters:
            random_state = hyperparameters.pop("random_state")
        else:
            random_state = generator.derive_seed()
        estimator = build_estimator(
            preset, problem_type, random_state=random_state, **hyperparameters
        )
        builder = cls(
            estimator,
            prediction_method,
            categorical_features=categorical_features,
            scale_numeric=scales_numeric_by_default(preset)
            if scale_numeric is None
            else scale_numeric,
            scale_target=scales_target_by_default(preset, problem_type),
            categorical_encoding=categorical_encoding,
            category_order=category_order,
            search=search,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            rng=generator,
        )
        builder._expected_problem_type = problem_type
        return builder

    def fit(self, X: DataFrame, y: Series, *, problem_type: str) -> ModelBuilder:
        """Fit the estimator (inside its preprocessing pipeline) and resolve the prediction method.

        Args:
            X: Training features with their raw columns.
            y: Training target.
            problem_type: ``"classification"`` or ``"regression"``.

        Returns:
            The builder itself.

        Raises:
            ValueError: If ``problem_type`` is unknown or differs from the
                preset's, the estimator lacks ``fit`` or the requested
                prediction method, ``scale_target`` is set for
                classification, or ``categorical_encoding="native"`` meets an
                estimator without ``categorical_features``.
        """
        if problem_type not in _PROBLEM_TYPES:
            raise ValueError("problem_type must be 'classification' or 'regression'")
        if self._expected_problem_type not in (None, problem_type):
            raise ValueError(
                f"this builder was created for {self._expected_problem_type}, not {problem_type}"
            )
        if not hasattr(self._estimator, "fit"):
            raise ValueError("estimator must expose fit")
        if self._scale_target and problem_type == "classification":
            raise ValueError("scale_target is only available for regression")

        model = self._assemble(X)
        with warnings.catch_warnings():
            if self._categorical_encoding == "native":
                # scikit-learn 1.10 forests with categorical_features fit their trees on
                # arrays and warn that those have no feature names: nothing to act on.
                warnings.filterwarnings(
                    "ignore", message="X does not have valid feature names", category=UserWarning
                )
            if self._search:
                model = self._fit_search(model, X, y, problem_type)
            else:
                model.fit(X, y)
        self._model = model
        self._resolved_method = self._resolve_method(model, problem_type)
        return self

    def prediction_callable(self) -> Callable[[DataFrame | ndarray], ndarray]:
        """Return callable using resolved estimator prediction method.

        Returns:
            A callable mapping a raw feature frame to a prediction array.

        Raises:
            ValueError: If the builder has not been fitted.
        """
        if self._resolved_method is None or self._model is None:
            raise ValueError("Builder must be fit before requesting prediction_callable")
        method = getattr(self._model, self._resolved_method)

        def _predict(X: DataFrame | ndarray) -> ndarray:
            return np.asarray(method(X))

        return _predict

    def class_names(self) -> list[str] | None:
        """Return class names when estimator exposes them.

        Returns:
            The fitted ``classes_`` as strings, in prediction-column order, or
            ``None`` for estimators without ``classes_``.
        """
        source = self._model if self._model is not None else self._estimator
        if hasattr(source, "classes_"):
            return [str(value) for value in np.asarray(source.classes_).tolist()]
        return None

    def best_params(self) -> dict[str, Any] | None:
        """Return the hyperparameters the search chose.

        Returns:
            One value per name of ``search``, or ``None`` when the builder has
            no search or is not fitted yet.
        """
        return None if self._best_params is None else dict(self._best_params)

    def cv_score(self) -> float | None:
        """Return the mean cross-validated score of the chosen hyperparameters.

        Returns:
            The score over the ``cv`` folds (R^2 or accuracy by default), or
            ``None`` when the builder has no search or is not fitted yet.
        """
        return self._cv_score

    def model(self) -> object:
        """Return the fitted model that receives the raw feature columns.

        Returns:
            The fitted estimator, or the fitted pipeline that wraps it.

        Raises:
            ValueError: If the builder has not been fitted.
        """
        if self._model is None:
            raise ValueError("Builder must be fit before requesting model")
        return self._model

    def _assemble(self, X: DataFrame) -> Any:
        """Return the unfitted model: the estimator plus the preprocessing it needs.

        Args:
            X: Training features.

        Returns:
            The estimator, a pipeline around it, or a target-scaling wrapper.
        """
        encode = self._encode_categorical
        if encode is None:
            encode = not isinstance(self._estimator, Pipeline)
        model: Any = self._estimator
        if isinstance(X, DataFrame):
            categorical = categorical_columns(X, self._categorical_features) if encode else []
            if categorical and self._categorical_encoding == "native":
                self._set_native_categories(categorical)
                categorical = []
            if categorical or self._scale_numeric:
                model = Pipeline(
                    [("preprocess", self._preprocessor(X, categorical)), ("estimator", model)]
                )
        elif self._scale_numeric:
            model = Pipeline([("preprocess", StandardScaler()), ("estimator", model)])
        if self._scale_target:
            model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
        return model

    def _set_native_categories(self, categorical: list[str]) -> None:
        """Name the categorical columns in the estimator's ``categorical_features``.

        Raises:
            ValueError: If the estimator has no ``categorical_features``
                parameter.
        """
        get_params = getattr(self._estimator, "get_params", None)
        set_params = getattr(self._estimator, "set_params", None)
        if get_params is None or set_params is None or "categorical_features" not in get_params():
            raise ValueError(
                f"categorical_encoding='native' needs an estimator with categorical_features "
                f"(such as a scikit-learn random forest), not {type(self._estimator).__name__}"
            )
        set_params(categorical_features=categorical)

    def _fit_search(self, model: Any, X: DataFrame, y: Series, problem_type: str) -> Any:
        """Run the cross-validated grid search and return the best model, refitted on ``X``.

        Args:
            model: The assembled, unfitted model.
            X: Training features.
            y: Training target.
            problem_type: ``"classification"`` or ``"regression"``.

        Returns:
            The best model of the search, fitted on all of ``X``.
        """
        prefix = self._estimator_prefix(model)
        folds_type = StratifiedKFold if problem_type == "classification" else KFold
        folds = folds_type(n_splits=self._cv, shuffle=True, random_state=self._fold_seed)
        grid = {prefix + name: list(values) for name, values in self._search.items()}
        search = GridSearchCV(
            model, grid, cv=folds, scoring=self._scoring, n_jobs=self._n_jobs, refit=True
        )
        search.fit(X, y)
        self._best_params = {name: search.best_params_[prefix + name] for name in self._search}
        self._cv_score = float(search.best_score_)
        return search.best_estimator_

    def _estimator_prefix(self, model: Any) -> str:
        """Return the parameter prefix of the builder's estimator inside the assembled model."""
        prefix = ""
        while model is not self._estimator:
            if isinstance(model, TransformedTargetRegressor):
                prefix, model = prefix + "regressor__", model.regressor
            else:
                name, model = model.steps[-1]
                prefix += f"{name}__"
        return prefix

    def _preprocessor(self, X: DataFrame, categorical: list[str]) -> ColumnTransformer:
        """Return the column transformer that encodes and scales the raw columns.

        Args:
            X: Training features.
            categorical: Columns to encode as categories.

        Returns:
            A column transformer with pandas output; unlisted columns pass
            through unchanged.
        """
        transformers: list[tuple[str, Any, list[str]]] = []
        if categorical:
            transformers.append(("categorical", self._encoder(X, categorical), categorical))
        numeric = [
            str(column)
            for column in X.columns
            if str(column) not in categorical and not is_categorical_column(X[column])
        ]
        if self._scale_numeric and numeric:
            transformers.append(("numeric", StandardScaler(), numeric))
        transformer = ColumnTransformer(
            transformers, remainder="passthrough", verbose_feature_names_out=False
        )
        transformer.set_output(transform="pandas")
        return transformer

    def _encoder(self, X: DataFrame, categorical: list[str]) -> Any:
        """Return the one-hot or ordinal encoder of the categorical columns.

        Raises:
            ValueError: If ``category_order`` names a column that is not
                encoded, or an order misses a category of the training data.
        """
        categories: str | list[list[Any]] = "auto"
        if self._category_order:
            unused = sorted(set(self._category_order) - set(categorical))
            if unused:
                raise ValueError(f"category_order names columns that are not categorical: {unused}")
            categories = [self._column_categories(X, column) for column in categorical]
        if self._categorical_encoding == "ordinal":
            return OrdinalEncoder(
                categories=categories, handle_unknown="use_encoded_value", unknown_value=-1
            )
        return OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=False)

    def _column_categories(self, X: DataFrame, column: str) -> list[Any]:
        """Return the categories of one column: its ``category_order``, else sorted."""
        observed = list(np.unique(X[column].dropna().to_numpy()))
        order = self._category_order.get(column)
        if order is None:
            return observed
        missing = [value for value in observed if value not in order]
        if missing:
            raise ValueError(f"category_order[{column!r}] misses the categories {missing}")
        return order

    def _resolve_method(self, model: Any, problem_type: str) -> str:
        """Return the prediction method to use on the fitted model.

        Args:
            model: Fitted model.
            problem_type: ``"classification"`` or ``"regression"``.

        Returns:
            The method name.

        Raises:
            ValueError: If the requested or required method is missing.
        """
        if self._prediction_method is not None:
            if not hasattr(model, self._prediction_method):
                raise ValueError(
                    f"Requested prediction method '{self._prediction_method}' is not supported"
                )
            return self._prediction_method
        if problem_type == "classification" and hasattr(model, "predict_proba"):
            return "predict_proba"
        if not hasattr(model, "predict"):
            raise ValueError("estimator must expose predict")
        return "predict"


def _validated_search(
    estimator: object, search: Mapping[str, Sequence[Any]] | None, cv: int
) -> dict[str, list[Any]]:
    """Return ``search`` as a plain dictionary of lists, after checking it.

    Raises:
        ValueError: If a name is not a parameter of ``estimator``, a name has
            no value, or ``cv`` is below 2.
        TypeError: If ``estimator`` has no ``get_params``.
    """
    if isinstance(cv, bool) or not isinstance(cv, int) or cv < 2:
        raise ValueError(f"cv must be an integer of at least 2, got {cv!r}")
    if not search:
        return {}
    get_params = getattr(estimator, "get_params", None)
    if get_params is None:
        raise TypeError("search needs a scikit-learn estimator (one with get_params)")
    valid = set(get_params())
    unknown = sorted(str(name) for name in search if name not in valid)
    if unknown:
        raise ValueError(
            f"unknown hyperparameter(s) {unknown} for {type(estimator).__name__}; "
            f"valid names: {sorted(valid)}"
        )
    grid = {str(name): list(values) for name, values in search.items()}
    empty = sorted(name for name, values in grid.items() if not values)
    if empty:
        raise ValueError(f"search gives no value for {empty}")
    return grid
