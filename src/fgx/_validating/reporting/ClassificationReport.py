"""Classification-focused validation report."""

from __future__ import annotations

import numpy as np
from numpy import ndarray

from fgx._validating.reporting.Report import Report


class ClassificationReport(Report):
    """Validation report exposing classification metrics.

    Metrics are computed from argmax labels derived from stored explanation and
    actual probability vectors. Raw probabilities remain available through the
    base :class:`Report` accessors for downstream analyses.
    """

    def accuracy(self) -> float:
        """Return the accuracy of the argmax labels of the explanation values.

        Returns:
            Fraction of points whose explanation and actual argmax agree, or
            ``0.0`` for an empty report.
        """
        actual_labels = self._actual_labels()
        predicted_labels = self._predicted_labels()
        if actual_labels.size == 0:
            return 0.0
        return float(np.mean(predicted_labels == actual_labels))

    def mean_baseline_accuracy(self) -> float:
        """Return the accuracy of the mean-prediction baseline.

        Returns:
            The baseline accuracy, or ``0.0`` for an empty report.
        """
        actual_labels = self._actual_labels()
        predicted_labels = self._labels_from_values(
            np.asarray(self.mean_baseline_values(), dtype=float)
        )
        if actual_labels.size == 0:
            return 0.0
        return float(np.mean(predicted_labels == actual_labels))

    def nn_baseline_accuracy(self, k: int = 1) -> float:
        """Return the accuracy of the nearest-neighbor baseline.

        Args:
            k: Number of neighbors of the baseline.

        Returns:
            The baseline accuracy, or ``0.0`` for an empty report.
        """
        actual_labels = self._actual_labels()
        predicted_labels = self._labels_from_values(
            np.asarray(self.nn_baseline_values(k), dtype=float)
        )
        if actual_labels.size == 0:
            return 0.0
        return float(np.mean(predicted_labels == actual_labels))

    def f1_score(self, class_label: str | int, average: str = "macro") -> float:
        """Return the F1 score for one class or averaged over the classes.

        Args:
            class_label: Class name or index; used by ``average="binary"``.
            average: ``"macro"`` (mean of the per-class scores),
                ``"binary"`` (the selected class) or ``"micro"`` (global
                counts).

        Returns:
            The F1 score.

        Raises:
            ValueError: If ``average`` or ``class_label`` is unknown.
        """
        if average == "macro":
            labels = [
                self._label_to_index(label)
                for label in self.configuration.base_configuration.classes()
            ]
            scores = [self._f1_for_index(label_index) for label_index in labels]
            return float(np.mean(scores)) if len(scores) > 0 else 0.0

        if average == "binary":
            label_index = self._label_to_index(class_label)
            return self._f1_for_index(label_index)

        if average == "micro":
            matrix = self.confusion_matrix()
            true_positive = float(np.trace(matrix))
            false_positive = float(np.sum(matrix, axis=0).sum() - true_positive)
            false_negative = float(np.sum(matrix, axis=1).sum() - true_positive)
            denominator = (2.0 * true_positive) + false_positive + false_negative
            if denominator == 0.0:
                return 0.0
            return (2.0 * true_positive) / denominator

        raise ValueError("average must be one of: macro, binary, micro")

    def precision(self, class_label: str | int) -> float:
        """Return the precision of one class.

        Args:
            class_label: Class name or index.

        Returns:
            True positives over predicted positives, or ``0.0`` when the class
            is never predicted.

        Raises:
            ValueError: If ``class_label`` is unknown.
        """
        label_index = self._label_to_index(class_label)
        matrix = self.confusion_matrix()
        true_positive = float(matrix[label_index, label_index])
        predicted_positive = float(np.sum(matrix[:, label_index]))
        if predicted_positive == 0.0:
            return 0.0
        return true_positive / predicted_positive

    def recall(self, class_label: str | int) -> float:
        """Return the recall of one class.

        Args:
            class_label: Class name or index.

        Returns:
            True positives over actual positives, or ``0.0`` when the class
            never occurs.

        Raises:
            ValueError: If ``class_label`` is unknown.
        """
        label_index = self._label_to_index(class_label)
        matrix = self.confusion_matrix()
        true_positive = float(matrix[label_index, label_index])
        actual_positive = float(np.sum(matrix[label_index, :]))
        if actual_positive == 0.0:
            return 0.0
        return true_positive / actual_positive

    def confusion_matrix(self) -> ndarray:
        """Return the confusion matrix of the argmax labels.

        Returns:
            Integer matrix whose entry ``[i, j]`` counts points of actual class
            ``i`` explained as class ``j``.
        """
        classes = self.configuration.base_configuration.classes()
        class_count = len(classes)
        matrix = np.zeros((class_count, class_count), dtype=int)

        actual_labels = self._actual_labels()
        predicted_labels = self._predicted_labels()
        for actual_label, predicted_label in zip(actual_labels, predicted_labels, strict=False):
            matrix[int(actual_label), int(predicted_label)] += 1
        return matrix

    def _predicted_labels(self) -> ndarray:
        """Return argmax labels for explanation values."""
        return self._labels_from_values(np.asarray(self.explanation_values(), dtype=float))

    def _labels_from_values(self, values: ndarray) -> ndarray:
        """Return argmax labels for an arbitrary probability array."""
        if values.size == 0:
            return np.asarray([], dtype=int)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        return np.asarray(np.argmax(values, axis=1), dtype=int)

    def _actual_labels(self) -> ndarray:
        """Return argmax labels for actual values."""
        values = np.asarray(self.actual_values(), dtype=float)
        if values.size == 0:
            return np.asarray([], dtype=int)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        return np.asarray(np.argmax(values, axis=1), dtype=int)

    def _label_to_index(self, class_label: str | int) -> int:
        """Resolve class label name/index to its integer index."""
        if isinstance(class_label, int):
            return class_label

        classes = self.configuration.base_configuration.classes()
        if class_label not in classes:
            raise ValueError(f"Unknown class label: {class_label}")
        return classes.index(class_label)

    def _f1_for_index(self, class_index: int) -> float:
        """Return F1 score for one class index."""
        precision = self.precision(class_index)
        recall = self.recall(class_index)
        denominator = precision + recall
        if denominator == 0.0:
            return 0.0
        return 2.0 * precision * recall / denominator
