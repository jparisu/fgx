"""Abstract configuration primitives for explanation-ready model inputs."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable

import numpy as np
from numpy import ndarray
from pandas import DataFrame


class BaseConfiguration(ABC):
    """Store a model callable and reference dataset for explanation workflows.

    The configuration keeps together the prediction callable and the dataset
    whose rows will be used as the base samples for later explanation steps.
    The callable contract is intentionally simple: it must accept either the
    configured :class:`~pandas.DataFrame` shape or an equivalent
    :class:`~numpy.ndarray`, and it must return its predictions as a NumPy
    array.
    """

    def __init__(
        self,
        model: Callable[[DataFrame | ndarray], ndarray],
        dataset: DataFrame | ndarray,
    ) -> None:
        """Initialize the configuration with a model callable and dataset.

        Args:
            model: Callable receiving a pandas DataFrame or NumPy array and
                returning a NumPy array of predictions.
            dataset: Reference dataset containing only the input features used
                by ``model``.

        Raises:
            TypeError: If ``model`` is not callable (e.g. a fitted estimator
                instead of its ``predict`` method).
            ValueError: If the dataset has no rows, or two DataFrame columns
                have the same name (compared as strings, so ``1`` and ``"1"``
                clash).

        Warns:
            UserWarning: If the dataset has a single row: the explanations
                need at least two rows to show anything.
        """
        _check_callable(model)
        _check_unique_columns(dataset)
        _check_row_count(dataset)
        self.model = model
        self.dataset = dataset
        self._real_predictions_cache: dict[str, ndarray] | None = None

    def features(self) -> list[str]:
        """Return the feature names represented by the configured dataset.

        Returns:
            The DataFrame column names (as strings), or ``"feature_0"``,
            ``"feature_1"``, ... for a NumPy dataset.
        """
        if isinstance(self.dataset, DataFrame):
            return [str(column) for column in self.dataset.columns]

        dataset = np.asarray(self.dataset)
        if dataset.ndim <= 1:
            feature_count = 1
        else:
            feature_count = int(dataset.shape[1])
        return [f"feature_{index}" for index in range(feature_count)]

    @abstractmethod
    def classes(self) -> list[str]:
        """Return the class names associated with the model output.

        Returns:
            One name per model output column.
        """

    def predict(self, X: DataFrame | ndarray) -> dict[str, ndarray]:
        """Run the model on ``X`` and return predictions keyed by class name.

        Args:
            X: Input rows in the layout of the configured dataset.

        Returns:
            One prediction array per class name of :meth:`classes`.

        Raises:
            ValueError: If the model output is not one- or two-dimensional or
                its width does not match the number of classes.
        """
        predictions = self._model_output(X)
        class_names = self.classes()

        if predictions.ndim == 0:
            predictions = predictions.reshape(1)

        if predictions.ndim == 1:
            if len(class_names) != 1:
                message = (
                    "Model produced a one-dimensional output, but "
                    f"{len(class_names)} classes were configured"
                )
                raise ValueError(message)
            return {class_names[0]: predictions}

        if predictions.ndim != 2:
            message = (
                "Model output must be a one- or two-dimensional ndarray, "
                f"got shape {predictions.shape}"
            )
            raise ValueError(message)

        if predictions.shape[1] != len(class_names):
            message = (
                f"Model output has {predictions.shape[1]} columns but "
                f"{len(class_names)} classes were configured"
            )
            raise ValueError(message)

        return {class_name: predictions[:, index] for index, class_name in enumerate(class_names)}

    def _model_output(self, X: DataFrame | ndarray) -> ndarray:
        """Run the model on ``X`` and check that it returned numbers.

        Args:
            X: Input rows in the layout of the configured dataset.

        Returns:
            The model output, before it is split by class.

        Raises:
            TypeError: If the output holds values that are not numbers; the
                message is :meth:`_non_numeric_message`.
        """
        predictions = np.asarray(self.model(X))
        if not _is_numeric(predictions):
            raise TypeError(self._non_numeric_message(str(predictions.reshape(-1)[0])))
        return predictions

    def _non_numeric_message(self, example: str) -> str:
        """Return the error message of a model that returned non-numeric values.

        Subclasses override it to say what their model should return.

        Args:
            example: One of the returned values, as text.

        Returns:
            The message.
        """
        return f"The model returned non-numeric values such as {example!r}; it must return numbers."

    def real_predictions(self) -> dict[str, ndarray]:
        """Return cached predictions for the configured reference dataset.

        Returns:
            The result of :meth:`predict` on :attr:`dataset`, computed once.
        """
        if self._real_predictions_cache is None:
            self._real_predictions_cache = self.predict(self.dataset)
        return self._real_predictions_cache


def _is_numeric(values: ndarray) -> bool:
    """Return whether ``values`` hold numbers, or values that convert to them.

    Args:
        values: The model output.

    Returns:
        ``True`` for a numeric dtype, or for any other dtype whose values all
        convert to ``float``.
    """
    if np.issubdtype(values.dtype, np.number):
        return True
    try:
        values.astype(float)
    except (TypeError, ValueError):
        return False
    return True


def _check_callable(model: object) -> None:
    """Reject a model that cannot be called.

    Args:
        model: The model callable.

    Raises:
        TypeError: If ``model`` is not callable.
    """
    if not callable(model):
        raise TypeError(
            f"model must be callable, got a {type(model).__name__} object; pass its "
            "prediction method, e.g. model.predict (regression) or model.predict_proba "
            "(classification)"
        )


def _check_row_count(dataset: DataFrame | ndarray) -> None:
    """Reject an empty dataset and warn about a dataset of one row.

    Args:
        dataset: The reference dataset.

    Raises:
        ValueError: If the dataset has no rows.
    """
    rows = len(dataset) if isinstance(dataset, DataFrame) else int(np.shape(dataset)[0])
    if rows == 0:
        raise ValueError("The dataset has no rows; the explanations average over its rows")
    if rows == 1:
        warnings.warn(
            "The dataset has a single row: the explanations need at least two rows "
            "to show anything.",
            UserWarning,
            stacklevel=4,
        )


def _check_unique_columns(dataset: DataFrame | ndarray) -> None:
    """Reject a DataFrame whose column names, as strings, are not unique.

    Feature names are the ``str`` of the column labels (see
    :meth:`BaseConfiguration.features`), so each must name one column.

    Args:
        dataset: The reference dataset.

    Raises:
        ValueError: If two columns have the same name.
    """
    if not isinstance(dataset, DataFrame):
        return
    counts = Counter(str(column) for column in dataset.columns)
    duplicated = sorted(name for name, count in counts.items() if count > 1)
    if duplicated:
        raise ValueError(f"The dataset has duplicated column names: {duplicated}")
