"""Scikit-learn estimator builder for datasetting pipelines."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy import ndarray
from pandas import DataFrame, Series
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fgx.datasetting._shared import categorical_columns, is_categorical_column
from fgx.datasetting.modeling.model_presets import (
    build_estimator,
    scales_numeric_by_default,
    scales_target_by_default,
)
from fgx.datasetting.modeling.ModelBuilder import ModelBuilder
from fgx.mathing.randoming import RandomGenerator, resolve_rng

_PROBLEM_TYPES = {"classification", "regression"}


class SklearnModelBuilder(ModelBuilder):
    """Fit sklearn estimators and expose prediction callables.

    The explained model always receives the raw feature columns, including
    text categories. When the training frame has categorical columns (text,
    category or boolean columns, plus ``categorical_features``) or
    ``scale_numeric`` is set, the estimator is fitted inside a
    :class:`sklearn.pipeline.Pipeline` whose first step one-hot encodes the
    categorical columns (``handle_unknown="ignore"``) and optionally
    standardizes the numeric ones. :meth:`model` returns that pipeline.

    Args:
        estimator: Unfitted scikit-learn estimator (or any object with
            ``fit`` and ``predict``).
        prediction_method: Method used for predictions. ``None`` picks
            ``predict_proba`` for classifiers that have it and ``predict``
            otherwise.
        categorical_features: Extra columns to one-hot encode even though they
            are numeric (for example integer-coded categories).
        scale_numeric: Standardize the numeric columns before the estimator.
        scale_target: Standardize the regression target around the estimator
            (:class:`sklearn.compose.TransformedTargetRegressor`).
        encode_categorical: One-hot encode the categorical columns. ``None``
            encodes them unless ``estimator`` is already a
            :class:`~sklearn.pipeline.Pipeline`, which is assumed to do its
            own preprocessing.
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
    ) -> None:
        """Initialize the builder (see the class docstring)."""
        self._estimator = estimator
        self._prediction_method = prediction_method
        self._categorical_features = tuple(categorical_features or ())
        self._scale_numeric = scale_numeric
        self._scale_target = scale_target
        self._encode_categorical = encode_categorical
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
        **hyperparameters: Any,
    ) -> SklearnModelBuilder:
        """Build a builder around a named model preset.

        Presets: ``"random_forest"``, ``"gradient_boosting"``, ``"knn"``,
        ``"mlp"`` and ``"linear"`` (Ridge for regression, LogisticRegression
        for classification); see :mod:`fgx.datasetting.modeling.model_presets`
        for their defaults. The estimator ``random_state`` is drawn from
        ``rng`` with :meth:`~fgx.mathing.randoming.RandomGenerator.derive_seed`,
        unless ``random_state`` is given as a hyperparameter.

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
            **hyperparameters: Estimator parameters that override the preset
                defaults.

        Returns:
            An unfitted builder.

        Raises:
            ValueError: If the preset, the problem type or a hyperparameter is
                unknown.
            TypeError: If ``rng`` is not a RandomGenerator, an integer or
                ``None``.
        """
        if "random_state" in hyperparameters:
            random_state = hyperparameters.pop("random_state")
        else:
            random_state = resolve_rng(rng).derive_seed()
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
                prediction method, or ``scale_target`` is set for
                classification.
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
            if categorical or self._scale_numeric:
                model = Pipeline(
                    [("preprocess", self._preprocessor(X, categorical)), ("estimator", model)]
                )
        elif self._scale_numeric:
            model = Pipeline([("preprocess", StandardScaler()), ("estimator", model)])
        if self._scale_target:
            model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
        return model

    def _preprocessor(self, X: DataFrame, categorical: list[str]) -> ColumnTransformer:
        """Return the column transformer that encodes and scales the raw columns.

        Args:
            X: Training features.
            categorical: Columns to one-hot encode.

        Returns:
            A column transformer with pandas output; unlisted columns pass
            through unchanged.
        """
        transformers: list[tuple[str, Any, list[str]]] = []
        if categorical:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            transformers.append(("categorical", encoder, categorical))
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
