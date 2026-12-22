"""Pipeline connecting a dataset asset and model builder."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy import ndarray
from pandas import DataFrame, Series, concat
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from fgx.coring.configuring.basing import (
    BaseConfiguration,
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.datasetting._shared import is_categorical_column
from fgx.datasetting.classifying import ClassificationDatasetAsset
from fgx.datasetting.DatasetAsset import DatasetAsset
from fgx.datasetting.modeling import ModelBuilder
from fgx.mathing.randoming import RandomGenerator, resolve_rng

_MISSING_STRATEGIES = ("drop", "impute")
_SPLITS = ("train", "test", "all")


class DatasetPipeline:
    """Prepare a dataset, fit a model on it and export a base configuration.

    :meth:`fit` runs these steps, which the CLI and the web app reuse:

    1. Rows with a missing target are dropped.
    2. Missing feature values are handled: ``missing="drop"`` drops the rows
       that have any; ``missing="impute"`` fills numeric columns with the
       training median and categorical columns with the training most
       frequent value. Infinite values (``inf``, ``-inf``) in float columns
       count as missing.
    3. When ``test_size > 0``, the rows are split into a training and a
       test part with a seed drawn from ``rng`` (stratified by class for
       classification unless ``stratify=False``). When a stratified split is
       impossible (a class with a single row, or fewer test or training rows
       than classes), the split is not stratified and a ``UserWarning``
       says why.
    4. The model builder is fitted on the training part. Categorical encoding
       and scaling happen inside the model (see
       :class:`~fgx.datasetting.modeling.SklearnModelBuilder`), so the
       explained model receives the raw columns.
    5. The model is scored on the test part: R^2 for regression, accuracy for
       classification.

    :meth:`base_configuration` then wraps the fitted model and one part of
    the data (by default the test part, as in the paper's experiments) for
    :class:`~fgx.coring.configuring.ExplanationConfiguration`.

    Args:
        dataset_asset: Dataset to fit.
        model_builder: Builder of the model to explain.
        test_size: Fraction of the rows held out for testing, in ``[0, 1)``.
            ``0`` (the default) trains and explains on every row.
        rng: Random source of the split: a
            :class:`~fgx.mathing.randoming.RandomGenerator`, an integer seed,
            or ``None`` for the library default generator. The split seed is
            drawn once, at construction, so :meth:`fit` is repeatable.
        stratify: Stratify the split by class when possible. ``None``
            stratifies classification datasets and not regression ones.
        missing: ``"drop"`` or ``"impute"`` (see above).

    Raises:
        ValueError: If ``test_size`` or ``missing`` is invalid, or
            ``stratify=True`` is requested for a regression dataset.
        TypeError: If ``rng`` is not a RandomGenerator, an integer or ``None``.
    """

    def __init__(
        self,
        dataset_asset: DatasetAsset,
        model_builder: ModelBuilder,
        *,
        test_size: float = 0.0,
        rng: RandomGenerator | int | None = None,
        stratify: bool | None = None,
        missing: str = "drop",
    ) -> None:
        """Initialize the pipeline (see the class docstring)."""
        if not 0.0 <= float(test_size) < 1.0:
            raise ValueError(f"test_size must be in [0, 1), got {test_size}")
        if missing not in _MISSING_STRATEGIES:
            raise ValueError(f"missing must be one of {_MISSING_STRATEGIES}, got {missing!r}")
        is_classification = dataset_asset.problem_type() == "classification"
        if stratify and not is_classification:
            raise ValueError("stratify is only available for classification datasets")

        self._dataset_asset = dataset_asset
        self._model_builder = model_builder
        self._test_size = float(test_size)
        self._stratify = is_classification if stratify is None else stratify
        self._missing = missing
        self._split_seed = resolve_rng(rng).derive_seed() if self._test_size > 0.0 else None
        self._is_fitted = False
        self._predict_callable: Callable[[DataFrame | ndarray], ndarray] | None = None
        self._train: tuple[DataFrame, Series] | None = None
        self._test: tuple[DataFrame, Series] | None = None
        self._test_score: float | None = None

    def fit(self) -> DatasetPipeline:
        """Prepare the data, fit the model builder and score it.

        Returns:
            The pipeline itself.

        Raises:
            ValueError: If no rows are left after dropping missing values, a
                column has no observed value to impute from, or the builder
                rejects the data.
        """
        features, target = self._clean(
            _infinities_as_missing(self._dataset_asset.feature_dataframe()),
            self._dataset_asset.target_series(),
        )
        train_x, test_x, train_y, test_y = self._split(features, target)
        if self._missing == "impute":
            fill_values = _imputation_values(train_x)
            train_x = train_x.fillna(fill_values)
            test_x = test_x.fillna(fill_values)

        self._model_builder.fit(train_x, train_y, problem_type=self._dataset_asset.problem_type())
        self._predict_callable = self._model_builder.prediction_callable()
        self._train = (train_x, train_y)
        self._test = (test_x, test_y)
        self._is_fitted = True
        self._test_score = self._score(test_x, test_y) if len(test_x) > 0 else None
        return self

    def predict_callable(self) -> Callable[[DataFrame | ndarray], ndarray]:
        """Return the fitted prediction callable.

        Returns:
            The callable of the fitted model builder.

        Raises:
            ValueError: If the pipeline has not been fitted.
        """
        if not self._is_fitted or self._predict_callable is None:
            raise ValueError("Pipeline must be fit before requesting predict_callable")
        return self._predict_callable

    def base_configuration(self, split: str | None = None) -> BaseConfiguration:
        """Create the matching classification/regression base configuration.

        Args:
            split: Rows used as the explanation dataset: ``"train"``,
                ``"test"`` or ``"all"`` (both). ``None`` uses the test part
                when there is one and the training part otherwise.

        Returns:
            A :class:`ClassificationBaseConfiguration` or
            :class:`RegressionBaseConfiguration` around the fitted model.

        Raises:
            ValueError: If the pipeline has not been fitted, ``split`` is
                unknown, or ``"test"`` is requested without a test part.
        """
        if not self._is_fitted:
            raise ValueError("Pipeline must be fit before requesting base_configuration")

        features = self._features_for(split)
        predict_callable = self.predict_callable()
        problem_type = self._dataset_asset.problem_type()

        if problem_type == "classification":
            return ClassificationBaseConfiguration(
                model=predict_callable,
                dataset=features,
                class_names=self._class_names(),
            )
        return RegressionBaseConfiguration(model=predict_callable, dataset=features)

    def train_features(self) -> DataFrame:
        """Return the training features after the missing-value step.

        Returns:
            A copy of the training feature frame (index ``0..n-1``).

        Raises:
            ValueError: If the pipeline has not been fitted.
        """
        return self._part("train")[0].copy()

    def train_target(self) -> Series:
        """Return the training target.

        Returns:
            A copy of the training target (index ``0..n-1``).

        Raises:
            ValueError: If the pipeline has not been fitted.
        """
        return self._part("train")[1].copy()

    def test_features(self) -> DataFrame:
        """Return the held-out test features (empty when ``test_size == 0``).

        Returns:
            A copy of the test feature frame (index ``0..n-1``).

        Raises:
            ValueError: If the pipeline has not been fitted.
        """
        return self._part("test")[0].copy()

    def test_target(self) -> Series:
        """Return the held-out test target (empty when ``test_size == 0``).

        Returns:
            A copy of the test target (index ``0..n-1``).

        Raises:
            ValueError: If the pipeline has not been fitted.
        """
        return self._part("test")[1].copy()

    def test_score(self) -> float | None:
        """Return the score of the fitted model on the test part.

        The score is R^2 for regression and accuracy for classification
        (the estimator's own ``score`` when it has one).

        Returns:
            The score, or ``None`` without a test part or when the predictions
            cannot be matched to the labels.

        Raises:
            ValueError: If the pipeline has not been fitted.
        """
        self._part("test")
        return self._test_score

    def fitted_model(self) -> object:
        """Return the fitted model (for example the scikit-learn pipeline).

        Returns:
            :meth:`ModelBuilder.model` of the attached builder.

        Raises:
            ValueError: If the pipeline has not been fitted.
        """
        if not self._is_fitted:
            raise ValueError("Pipeline must be fit before requesting fitted_model")
        return self._model_builder.model()

    def dataset_asset(self) -> DatasetAsset:
        """Return attached dataset asset.

        Returns:
            The dataset asset given at construction.
        """
        return self._dataset_asset

    def model_builder(self) -> ModelBuilder:
        """Return attached model builder.

        Returns:
            The model builder given at construction.
        """
        return self._model_builder

    def is_fitted(self) -> bool:
        """Return whether pipeline fit has completed.

        Returns:
            ``True`` after a successful :meth:`fit`.
        """
        return self._is_fitted

    def _clean(self, features: DataFrame, target: Series) -> tuple[DataFrame, Series]:
        """Drop rows without target and, with ``missing="drop"``, rows with missing features.

        Args:
            features: Raw feature frame.
            target: Raw target.

        Returns:
            The kept rows.

        Raises:
            ValueError: If no row is left.
        """
        keep = np.asarray(target.notna(), dtype=bool)
        if self._missing == "drop":
            keep = keep & np.asarray(features.notna().all(axis=1), dtype=bool)
        if not keep.any():
            raise ValueError("no rows are left after removing missing values")
        return features.loc[keep], target.loc[keep]

    def _split(
        self, features: DataFrame, target: Series
    ) -> tuple[DataFrame, DataFrame, Series, Series]:
        """Split the rows into the training and the test part.

        Args:
            features: Cleaned feature frame.
            target: Cleaned target.

        Returns:
            Training features, test features, training target and test target,
            each with a fresh ``0..n-1`` index.
        """
        if self._split_seed is None:
            empty = features.iloc[0:0]
            return (
                features.reset_index(drop=True),
                empty.reset_index(drop=True),
                target.reset_index(drop=True),
                target.iloc[0:0].reset_index(drop=True),
            )
        train_x, test_x, train_y, test_y = train_test_split(
            features,
            target,
            test_size=self._test_size,
            random_state=self._split_seed,
            shuffle=True,
            stratify=target if self._stratify and self._can_stratify(target) else None,
        )
        return (
            train_x.reset_index(drop=True),
            test_x.reset_index(drop=True),
            train_y.reset_index(drop=True),
            test_y.reset_index(drop=True),
        )

    def _can_stratify(self, target: Series) -> bool:
        """Return whether a stratified split is possible; warn with the reason when not.

        Args:
            target: Cleaned target.

        Returns:
            ``False`` when a class has a single row or the test or training
            part has fewer rows than there are classes.
        """
        counts = target.value_counts()
        n_test = math.ceil(self._test_size * len(target))
        n_train = len(target) - n_test
        single = [str(label) for label, count in counts.items() if count < 2]
        if single:
            reason = f"{_classes_text(single)} a single row"
        elif min(n_test, n_train) < len(counts):
            reason = (
                f"the {n_test} test and {n_train} training rows cannot each hold all "
                f"{len(counts)} classes"
            )
        else:
            return True
        warnings.warn(f"The train/test split is not stratified: {reason}.", stacklevel=4)
        return False

    def _part(self, name: str) -> tuple[DataFrame, Series]:
        """Return the stored training or test part.

        Args:
            name: ``"train"`` or ``"test"``.

        Returns:
            The features and target of that part.

        Raises:
            ValueError: If the pipeline has not been fitted.
        """
        part = self._train if name == "train" else self._test
        if not self._is_fitted or part is None:
            raise ValueError(f"Pipeline must be fit before requesting the {name} data")
        return part

    def _features_for(self, split: str | None) -> DataFrame:
        """Return the feature frame of a split for the base configuration.

        Args:
            split: ``"train"``, ``"test"``, ``"all"`` or ``None``.

        Returns:
            The feature frame.

        Raises:
            ValueError: If ``split`` is unknown or the test part is empty.
        """
        train_x = self._part("train")[0]
        test_x = self._part("test")[0]
        if split is None:
            split = "test" if len(test_x) > 0 else "train"
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
        if split == "test":
            if len(test_x) == 0:
                raise ValueError("there is no test split: create the pipeline with test_size > 0")
            return test_x.copy()
        if split == "train":
            return train_x.copy()
        return concat([train_x, test_x], ignore_index=True)

    def _class_names(self) -> list[str] | None:
        """Return the class names of the prediction columns.

        When the model's class labels are the dataset's class names (for
        example text labels), the model's column order is kept. When they are
        codes of the same count (for example ``0, 1, 2``), the dataset's names
        replace them. Otherwise the model's names are used.

        Returns:
            Class names, or ``None`` when neither side knows them.
        """
        model_names = self._model_builder.class_names()
        dataset_names = (
            self._dataset_asset.class_names()
            if isinstance(self._dataset_asset, ClassificationDatasetAsset)
            else None
        )
        if not dataset_names:
            return model_names
        if model_names is None:
            return dataset_names
        if set(model_names) != set(dataset_names) and len(model_names) == len(dataset_names):
            return dataset_names
        return model_names

    def _score(self, features: DataFrame, target: Series) -> float | None:
        """Score the fitted model on held-out rows.

        Args:
            features: Test features.
            target: Test target.

        Returns:
            R^2 or accuracy, or ``None`` when the class predictions cannot be
            matched to the labels.
        """
        model = self._model_builder.model()
        score_method = getattr(model, "score", None)
        if callable(score_method):
            return float(score_method(features, target))
        predictions = np.asarray(self.predict_callable()(features))
        if self._dataset_asset.problem_type() == "regression":
            return float(r2_score(target.to_numpy(dtype=float), predictions.reshape(-1)))
        return _accuracy(predictions, target, self._model_builder.class_names())


def _infinities_as_missing(features: DataFrame) -> DataFrame:
    """Return the features with infinite float values replaced by NaN.

    Args:
        features: Raw feature frame.

    Returns:
        The same frame when no float column holds an infinite value, else a copy.
    """
    columns = [
        name
        for name in features.columns
        if features[name].dtype.kind == "f" and features[name].isin([np.inf, -np.inf]).any()
    ]
    if not columns:
        return features
    features = features.copy()
    for name in columns:
        features[name] = features[name].mask(features[name].isin([np.inf, -np.inf]))
    return features


def _classes_text(labels: list[str]) -> str:
    """Return ``"the class 'a' has"`` or ``"the classes ['a', 'b'] have"``."""
    if len(labels) == 1:
        return f"the class {labels[0]!r} has"
    return f"the classes {labels} have"


def _imputation_values(features: DataFrame) -> dict[str, Any]:
    """Return the fill value of every column: median if numeric, else most frequent.

    Args:
        features: Training features.

    Returns:
        Mapping from column name to fill value.

    Raises:
        ValueError: If a column has no observed value.
    """
    values: dict[str, Any] = {}
    for column in features.columns:
        observed = features[column].dropna()
        if observed.empty:
            raise ValueError(
                f"column '{column}' has no observed value to impute from in the training rows; "
                "drop the column"
            )
        if is_categorical_column(features[column]):
            values[str(column)] = observed.mode().iloc[0]
        else:
            values[str(column)] = observed.median()
    return values


def _accuracy(predictions: ndarray, target: Series, class_names: list[str] | None) -> float | None:
    """Return the accuracy of class predictions or class probabilities.

    Args:
        predictions: Labels ``(n,)`` or probabilities ``(n, n_classes)``.
        target: True labels.
        class_names: Names of the probability columns, when known.

    Returns:
        The accuracy, or ``None`` when probability columns cannot be matched
        to the labels.
    """
    labels = target.to_numpy()
    if predictions.ndim == 1:
        return float(np.mean(predictions.astype(str) == labels.astype(str)))
    winners = np.argmax(predictions, axis=1)
    label_text = labels.astype(str)
    if class_names is not None and set(label_text) <= set(class_names):
        return float(np.mean(np.asarray(class_names)[winners] == label_text))
    if np.issubdtype(labels.dtype, np.integer) and np.all(
        (labels >= 0) & (labels < predictions.shape[1])
    ):
        return float(np.mean(winners == labels))
    return None
