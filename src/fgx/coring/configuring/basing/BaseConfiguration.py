"""Abstract configuration primitives for explanation-ready model inputs."""

from __future__ import annotations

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
            ValueError: If two DataFrame columns have the same name (compared
                as strings, so ``1`` and ``"1"`` clash).
        """
        _check_unique_columns(dataset)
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
        """Run the model on ``X`` and return its raw output as an array.

        Subclasses extend this to reject outputs they cannot explain.

        Args:
            X: Input rows in the layout of the configured dataset.

        Returns:
            The model output, before it is split by class.
        """
        return np.asarray(self.model(X))

    def get_real_predictions(self) -> dict[str, ndarray]:
        """Return cached predictions for the configured reference dataset.

        Returns:
            The result of :meth:`predict` on :attr:`dataset`, computed once.
        """
        if self._real_predictions_cache is None:
            self._real_predictions_cache = self.predict(self.dataset)
        return self._real_predictions_cache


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
