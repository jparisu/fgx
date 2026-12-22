"""Base report abstraction for validation runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy import ndarray

from fgx._validating.ValidationConfiguration import ValidationConfiguration
from fgx.coring.configuring.basing import (
    BaseConfiguration,
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import FeatureConfiguration, NumericalFeatureConfiguration
from fgx.mathing.localiting import UniformLocality

_FORMAT_VERSION = 2


class Report:
    """Base report storing per-point validation outputs.

    Each stored point contains:
    - ``explanation_value``: weighted statistic over the explanation grid.
    - ``actual_value``: model prediction for the full held-out point.
    - ``weight_sum``: total locality support across grid points.
    - ``feature_coords``: values of the studied features at the held-out point.
    - ``mean_baseline_value``: mean training prediction used as a naive baseline.
    - ``nn_baseline_values``: per-k nearest-neighbor baseline predictions.
    """

    def __init__(self, configuration: ValidationConfiguration) -> None:
        """Create an empty report.

        Args:
            configuration: Configuration the report belongs to.
        """
        self.configuration = configuration
        self._explanation_values: list[ndarray | float] = []
        self._actual_values: list[ndarray | float] = []
        self._weight_sums: list[float] = []
        self._feature_coords: list[dict[str, Any]] = []
        self._mean_baseline_values: list[ndarray | float] = []
        self._nn_baseline_values: dict[int, list[ndarray | float]] = {}

    @property
    def n_points(self) -> int:
        """Return the number of points stored in this report.

        Returns:
            Number of points.
        """
        return len(self._weight_sums)

    def add_point(
        self,
        explanation_value: ndarray | float,
        actual_value: ndarray | float,
        weight_sum: float,
        feature_coords: dict[str, Any],
        mean_baseline_value: ndarray | float | None = None,
        nn_baseline_values: dict[int, ndarray | float] | None = None,
    ) -> None:
        """Store one validation result point in the report.

        Args:
            explanation_value: Weighted statistic over the explanation grid
                (a float, or one value per class).
            actual_value: Model prediction at the held-out point.
            weight_sum: Total locality weight of the held-out point.
            feature_coords: Values of the studied features at the point.
            mean_baseline_value: Mean-prediction baseline, if computed.
            nn_baseline_values: Nearest-neighbor baselines by neighbor count,
                if computed.
        """
        self._explanation_values.append(explanation_value)
        self._actual_values.append(actual_value)
        self._weight_sums.append(float(weight_sum))
        self._feature_coords.append(dict(feature_coords))
        if mean_baseline_value is not None:
            self._mean_baseline_values.append(mean_baseline_value)
        if nn_baseline_values is not None:
            for kn, value in nn_baseline_values.items():
                if kn not in self._nn_baseline_values:
                    self._nn_baseline_values[kn] = []
                self._nn_baseline_values[kn].append(value)

    def explanation_values(self) -> ndarray:
        """Return explanation values across all stored points.

        Returns:
            Float array ``(n,)``, or ``(n, n_classes)`` for classification.
        """
        return _stack_values(self._explanation_values)

    def actual_values(self) -> ndarray:
        """Return actual values across all stored points.

        Returns:
            Float array ``(n,)``, or ``(n, n_classes)`` for classification.
        """
        return _stack_values(self._actual_values)

    def weight_sums(self) -> ndarray:
        """Return weight sums across all stored points.

        Returns:
            Float array ``(n,)``.
        """
        return np.asarray(self._weight_sums, dtype=float)

    def feature_coords(self, feature: str) -> ndarray:
        """Return coordinate values for one studied feature.

        Args:
            feature: Studied feature name.

        Returns:
            Array with the feature value of every stored point.

        Raises:
            KeyError: If ``feature`` was not studied.
        """
        return np.asarray([coords[feature] for coords in self._feature_coords])

    def mean_baseline_values(self) -> ndarray:
        """Return mean-baseline values across all stored points.

        Returns:
            Float array, empty when no baseline was stored.
        """
        return _stack_values(self._mean_baseline_values)

    def nn_baseline_values(self, k: int) -> ndarray:
        """Return nearest-neighbor baseline values for the given k.

        Args:
            k: Number of neighbors of the baseline.

        Returns:
            Float array, empty when that baseline was not stored.
        """
        return _stack_values(self._nn_baseline_values.get(k, []))

    def errors(self) -> ndarray:
        """Return element-wise explanation minus actual values.

        Returns:
            Float array of errors.
        """
        return np.asarray(self.explanation_values() - self.actual_values(), dtype=float)

    def mean_baseline_errors(self) -> ndarray:
        """Return element-wise mean-baseline minus actual values.

        Returns:
            Float array of baseline errors.
        """
        return np.asarray(self.mean_baseline_values() - self.actual_values(), dtype=float)

    def nn_baseline_errors(self, k: int) -> ndarray:
        """Return element-wise nearest-neighbor baseline minus actual values.

        Args:
            k: Number of neighbors of the baseline.

        Returns:
            Float array of baseline errors.
        """
        return np.asarray(self.nn_baseline_values(k) - self.actual_values(), dtype=float)

    def save(self, path: Path) -> None:
        """Persist the report to disk as a NumPy ``.npz`` archive.

        Every array is numeric or text, and the studied-feature coordinates
        are stored as JSON, so :meth:`load` never needs pickle.

        Args:
            path: Destination file; parent directories are created.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        nn_arrays: dict[str, Any] = {
            f"nn_baseline_k{kn}": _stack_values(values)
            for kn, values in self._nn_baseline_values.items()
        }
        np.savez(
            destination,
            format_version=np.asarray(_FORMAT_VERSION),
            report_type=np.asarray(type(self).__name__),
            configuration_kind=np.asarray(_configuration_kind(self.configuration)),
            class_names=_text_array(self.configuration.base_configuration.classes()),
            feature_names=_text_array(
                [
                    feature_configuration.study_feature
                    for feature_configuration in self.configuration.feature_configurations
                ]
            ),
            k=np.asarray(self.configuration.k),
            statistic=np.asarray(self.configuration.statistic),
            explanation_values=_stack_values(self._explanation_values),
            actual_values=_stack_values(self._actual_values),
            weight_sums=np.asarray(self._weight_sums, dtype=float),
            feature_coords=np.asarray(json.dumps(self._feature_coords, default=_json_default)),
            mean_baseline_values=_stack_values(self._mean_baseline_values),
            nn_k_list=np.asarray(sorted(self._nn_baseline_values.keys()), dtype=int),
            **nn_arrays,
        )

    @classmethod
    def load(cls, path: Path, *, allow_pickle: bool = False) -> Report:
        """Load a persisted report from disk.

        The loaded report keeps the stored values and a minimal configuration
        (problem kind, class names, studied features, ``k`` and statistic);
        the original model and locality are not stored.

        Args:
            path: File written by :meth:`save`.
            allow_pickle: Allow the Python-object arrays of reports saved by
                fgx versions before 1.0. Loading such a file can execute
                arbitrary code: enable it only for files you trust.

        Returns:
            A :class:`ClassificationReport` or :class:`RegressionReport`.

        Raises:
            ValueError: If the file holds Python objects and ``allow_pickle``
                is false, or its report type or kind is unknown.
        """
        source = Path(path)
        try:
            with np.load(source, allow_pickle=allow_pickle) as raw:
                return _report_from_archive(raw)
        except ValueError as error:
            if "allow_pickle" not in str(error):
                raise
            raise ValueError(
                f"{source} stores Python objects (a report saved before fgx 1.0). Load it "
                "with Report.load(path, allow_pickle=True) only if you trust the file."
            ) from error


def _report_from_archive(raw: Any) -> Report:
    """Rebuild a report from an opened ``.npz`` archive.

    Args:
        raw: Archive returned by :func:`numpy.load`.

    Returns:
        The report.

    Raises:
        ValueError: If the report type is unknown.
    """
    from fgx._validating.reporting.ClassificationReport import ClassificationReport
    from fgx._validating.reporting.RegressionReport import RegressionReport

    report_by_type: dict[str, type[Report]] = {
        "ClassificationReport": ClassificationReport,
        "RegressionReport": RegressionReport,
    }
    report_type = str(raw["report_type"].item())
    if report_type not in report_by_type:
        raise ValueError(f"Unsupported report type: {report_type}")

    report = report_by_type[report_type](_load_configuration(raw))
    explanations = raw["explanation_values"]
    actual_values = raw["actual_values"]
    weight_sums = raw["weight_sums"]
    feature_coords = _load_feature_coords(raw)
    mean_baselines = raw["mean_baseline_values"] if "mean_baseline_values" in raw else []
    nn_k_list = [int(kn) for kn in raw["nn_k_list"].tolist()] if "nn_k_list" in raw else []
    nn_baseline_arrays = {
        kn: raw[f"nn_baseline_k{kn}"] for kn in nn_k_list if f"nn_baseline_k{kn}" in raw
    }

    for i, (explanation, actual, weight_sum, coords) in enumerate(
        zip(explanations, actual_values, weight_sums, feature_coords, strict=False)
    ):
        nn_baselines_point = {
            kn: _stored_value(values[i])
            for kn, values in nn_baseline_arrays.items()
            if i < len(values)
        }
        report.add_point(
            explanation_value=_stored_value(explanation),
            actual_value=_stored_value(actual),
            weight_sum=float(weight_sum),
            feature_coords=dict(coords),
            mean_baseline_value=(
                _stored_value(mean_baselines[i]) if i < len(mean_baselines) else None
            ),
            nn_baseline_values=nn_baselines_point or None,
        )
    return report


def _load_feature_coords(raw: Any) -> list[dict[str, Any]]:
    """Return the stored studied-feature coordinates of every point.

    Args:
        raw: Opened archive (current JSON format or the legacy object array).

    Returns:
        One mapping per stored point.
    """
    stored = raw["feature_coords"]
    if stored.ndim == 0 and stored.dtype.kind == "U":
        decoded = json.loads(str(stored.item()))
        return [dict(item) for item in decoded]
    return [dict(item) for item in stored]


def _stored_value(value: Any) -> ndarray | float:
    """Return a stored per-point value as a float or a float vector.

    Args:
        value: Scalar or array read from the archive.

    Returns:
        A float for scalars, a float array otherwise.
    """
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        return float(array)
    return array


def _text_array(values: list[str]) -> ndarray:
    """Return strings as a NumPy unicode array (never an object array).

    Args:
        values: Strings to store.

    Returns:
        Unicode array, also when ``values`` is empty.
    """
    return np.asarray([str(value) for value in values], dtype=str)


def _json_default(value: Any) -> Any:
    """Convert NumPy scalars and other objects for :func:`json.dumps`.

    Args:
        value: Object that JSON cannot encode directly.

    Returns:
        A Python scalar for NumPy scalars, the text form otherwise.
    """
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _stack_values(values: list[ndarray | float]) -> ndarray:
    """Return values as a dense numeric ndarray."""
    if len(values) == 0:
        return np.asarray([])

    normalized = [np.asarray(value) for value in values]
    first = normalized[0]
    if first.ndim == 0:
        return np.asarray([float(value.item()) for value in normalized], dtype=float)

    return np.asarray(normalized, dtype=float)


def _configuration_kind(configuration: ValidationConfiguration) -> str:
    """Return serialized kind for the base configuration subtype."""
    if isinstance(configuration.base_configuration, ClassificationBaseConfiguration):
        return "classification"
    if isinstance(configuration.base_configuration, RegressionBaseConfiguration):
        return "regression"
    raise ValueError("Unsupported BaseConfiguration subtype for report persistence")


def _load_configuration(raw: Any) -> ValidationConfiguration:
    """Reconstruct a minimal validation configuration from persisted metadata."""
    kind = str(raw["configuration_kind"].item())
    class_names = [str(value) for value in raw["class_names"].tolist()]
    feature_names = [str(value) for value in raw["feature_names"].tolist()]
    k = int(raw["k"].item())
    statistic = str(raw["statistic"].item())
    base_configuration: BaseConfiguration

    if kind == "classification":
        feature_count = max(len(feature_names), 1)
        dataset = np.zeros((1, feature_count), dtype=float)
        base_configuration = ClassificationBaseConfiguration(
            model=_classification_placeholder_model,
            dataset=dataset,
            class_names=class_names if len(class_names) > 0 else ["class_0"],
        )
    elif kind == "regression":
        feature_count = max(len(feature_names), 1)
        dataset = np.zeros((1, feature_count), dtype=float)
        base_configuration = RegressionBaseConfiguration(
            model=_regression_placeholder_model,
            dataset=dataset,
        )
    else:
        raise ValueError(f"Unsupported configuration kind: {kind}")

    restored_features = cast(
        list[FeatureConfiguration],
        [
            NumericalFeatureConfiguration(name, np.asarray([0.0]))
            for name in (feature_names if len(feature_names) > 0 else ["feature_0"])
        ],
    )

    return ValidationConfiguration(
        base_configuration=base_configuration,
        locality=UniformLocality(),
        feature_configurations=restored_features,
        k=k,
        statistic=statistic,
    )


def _regression_placeholder_model(X: Any) -> ndarray:
    """Return a zero regression output for persistence reconstruction."""
    array = np.asarray(X)
    length = int(array.shape[0]) if array.ndim > 0 else 1
    return np.zeros(length, dtype=float)


def _classification_placeholder_model(X: Any) -> ndarray:
    """Return a one-class probability output for persistence reconstruction."""
    array = np.asarray(X)
    length = int(array.shape[0]) if array.ndim > 0 else 1
    return np.ones((length, 1), dtype=float)
