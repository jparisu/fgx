"""Classification-specific base configuration helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy import ndarray
from pandas import DataFrame

from fgx.coring.configuring.basing.BaseConfiguration import BaseConfiguration


class ClassificationBaseConfiguration(BaseConfiguration):
    """Base configuration for classification models.

    The model returns one probability per class, ``f_{c_k}(x)`` (paper
    Eq. (8)). When explicit ``class_names`` are not provided, the class labels
    are inferred on first use. If ``model`` is a bound method of a fitted
    estimator with a ``classes_`` attribute (for example
    ``classifier.predict_proba``) and its output has one column per entry of
    ``classes_``, those labels are used (as strings). Otherwise the labels
    follow the output width: a one-dimensional output yields a single
    ``"class_0"`` label, while a two-dimensional output with ``K`` columns
    yields ``"class_0"`` through ``"class_{K-1}"``.

    The model must return numbers: pass ``classifier.predict_proba``, not
    ``classifier.predict``, whose labels raise a :class:`TypeError`.
    """

    def __init__(
        self,
        model: Callable[[DataFrame | ndarray], ndarray],
        dataset: DataFrame | ndarray,
        class_names: list[str] | None = None,
    ) -> None:
        """Initialize the classification configuration.

        Args:
            model: Callable receiving a pandas DataFrame or NumPy array and
                returning classification scores or probabilities as an ndarray.
            dataset: Reference feature dataset used to infer prediction shape.
            class_names: Optional explicit class labels. When omitted, labels
                are inferred from the estimator's ``classes_`` or from the model
                output shape on ``dataset``.
        """
        super().__init__(model=model, dataset=dataset)
        self._class_names = None if class_names is None else list(class_names)

    def classes(self) -> list[str]:
        """Return the class names for the configured classification model.

        Returns:
            The explicit ``class_names``, or the inferred labels (the
            estimator's ``classes_`` when they match the output width,
            ``"class_0"``, ``"class_1"``, ... otherwise). Inference calls the
            model once on the dataset and is cached.

        Raises:
            TypeError: If inference runs and the model returns non-numeric
                values, such as the labels of ``predict``.
        """
        if self._class_names is not None:
            return list(self._class_names)

        predictions = self._model_output(self.dataset)
        if predictions.ndim <= 1:
            class_count = 1
        else:
            class_count = int(predictions.shape[1])

        estimator_names = _estimator_class_names(self.model)
        if estimator_names is not None and len(estimator_names) == class_count:
            self._class_names = estimator_names
        else:
            self._class_names = [f"class_{index}" for index in range(class_count)]
        return list(self._class_names)

    def _model_output(self, X: DataFrame | ndarray) -> ndarray:
        """Run the model on ``X`` and check that it returned numbers.

        Args:
            X: Input rows in the layout of the configured dataset.

        Returns:
            The model output, before it is split by class.

        Raises:
            TypeError: If the output holds values that are not numbers.
        """
        predictions = super()._model_output(X)
        if not _is_numeric(predictions):
            example = str(predictions.reshape(-1)[0])
            raise TypeError(
                f"The classification model returned non-numeric values such as {example!r}. "
                "Pass the probabilities, one column per class (for example "
                "classifier.predict_proba), not the predicted labels of classifier.predict."
            )
        return predictions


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


def _estimator_class_names(model: object) -> list[str] | None:
    """Return the ``classes_`` of the estimator a bound method belongs to.

    Args:
        model: The model callable.

    Returns:
        The class labels as unique strings, or ``None`` when ``model`` is not
        a bound method of an estimator with a usable ``classes_`` attribute.
    """
    owner = getattr(model, "__self__", None)
    if owner is None:
        return None
    try:
        classes = getattr(owner, "classes_", None)
    except Exception:  # an unfitted estimator may raise anything from classes_
        return None
    if classes is None:
        return None
    try:
        names = [str(label) for label in np.asarray(classes).reshape(-1).tolist()]
    except (TypeError, ValueError):
        return None
    if len(names) == 0 or len(set(names)) != len(names):
        return None
    return names
