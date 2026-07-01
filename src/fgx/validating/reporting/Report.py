"""Base report abstraction for validation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy import ndarray

from fgx.coring.configuring.basing import (
    BaseConfiguration,
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import FeatureConfiguration, NumericalFeatureConfiguration
from fgx.mathing.localiting import UniformLocality
from fgx.validating.ValidationConfiguration import ValidationConfiguration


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
        self.configuration = configuration
        self._explanation_values: list[ndarray | float] = []
        self._actual_values: list[ndarray | float] = []
        self._weight_sums: list[float] = []
        self._feature_coords: list[dict[str, Any]] = []
        self._mean_baseline_values: list[ndarray | float] = []
        self._nn_baseline_values: dict[int, list[ndarray | float]] = {}

    @property
    def n_points(self) -> int:
        """Return the number of points stored in this report."""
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
        """Store one validation result point in the report."""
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
        """Return explanation values across all stored points."""
        return _stack_values(self._explanation_values)

    def actual_values(self) -> ndarray:
        """Return actual values across all stored points."""
        return _stack_values(self._actual_values)

    def weight_sums(self) -> ndarray:
        """Return weight sums across all stored points."""
        return np.asarray(self._weight_sums, dtype=float)

    def feature_coords(self, feature: str) -> ndarray:
        """Return coordinate values for one studied feature."""
        return np.asarray([coords[feature] for coords in self._feature_coords])

    def mean_baseline_values(self) -> ndarray:
        """Return mean-baseline values across all stored points."""
        return _stack_values(self._mean_baseline_values)

    def nn_baseline_values(self, k: int) -> ndarray:
        """Return nearest-neighbor baseline values for the given k."""
        return _stack_values(self._nn_baseline_values.get(k, []))

    def errors(self) -> ndarray:
        """Return element-wise explanation minus actual values."""
        return np.asarray(self.explanation_values() - self.actual_values(), dtype=float)

    def mean_baseline_errors(self) -> ndarray:
        """Return element-wise mean-baseline minus actual values."""
        return np.asarray(self.mean_baseline_values() - self.actual_values(), dtype=float)

    def nn_baseline_errors(self, k: int) -> ndarray:
        """Return element-wise nearest-neighbor baseline minus actual values for the given k."""
        return np.asarray(self.nn_baseline_values(k) - self.actual_values(), dtype=float)

    def save(self, path: Path) -> None:
        """Persist the report to disk."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        nn_arrays: dict[str, Any] = {
            f"nn_baseline_k{kn}": np.asarray(values, dtype=object)
            for kn, values in self._nn_baseline_values.items()
        }
        np.savez(
            destination,
            report_type=np.asarray(type(self).__name__),
            configuration_kind=np.asarray(_configuration_kind(self.configuration)),
            class_names=np.asarray(self.configuration.base_configuration.classes(), dtype=object),
            feature_names=np.asarray(
                [
                    feature_configuration.study_feature
                    for feature_configuration in self.configuration.feature_configurations
                ],
                dtype=object,
            ),
            k=np.asarray(self.configuration.k),
            statistic=np.asarray(self.configuration.statistic),
            explanation_values=np.asarray(self._explanation_values, dtype=object),
            actual_values=np.asarray(self._actual_values, dtype=object),
            weight_sums=np.asarray(self._weight_sums, dtype=float),
            feature_coords=np.asarray(self._feature_coords, dtype=object),
            mean_baseline_values=np.asarray(self._mean_baseline_values, dtype=object),
            nn_k_list=np.asarray(sorted(self._nn_baseline_values.keys()), dtype=int),
            **nn_arrays,
        )

    @classmethod
    def load(cls, path: Path) -> Report:
        """Load a persisted report from disk."""
        source = Path(path)
        with np.load(source, allow_pickle=True) as raw:
            report_type = str(raw["report_type"].item())
            configuration = _load_configuration(raw)

            from fgx.validating.reporting.ClassificationReport import ClassificationReport
            from fgx.validating.reporting.RegressionReport import RegressionReport

            report_by_type = {
                "ClassificationReport": ClassificationReport,
                "RegressionReport": RegressionReport,
            }
            if report_type not in report_by_type:
                raise ValueError(f"Unsupported report type: {report_type}")

            report = report_by_type[report_type](configuration)
            explanations = raw["explanation_values"]
            actual_values = raw["actual_values"]
            weight_sums = raw["weight_sums"]
            feature_coords = raw["feature_coords"]

            mean_baselines = (
                raw["mean_baseline_values"] if "mean_baseline_values" in raw else np.asarray([])
            )
            nn_k_list = [int(kn) for kn in raw["nn_k_list"].tolist()] if "nn_k_list" in raw else []
            nn_baseline_arrays = {
                kn: raw[f"nn_baseline_k{kn}"] for kn in nn_k_list if f"nn_baseline_k{kn}" in raw
            }

            for i, (explanation, actual, weight_sum, coords) in enumerate(
                zip(explanations, actual_values, weight_sums, feature_coords, strict=False)
            ):
                mean_baseline_value: ndarray | float | None = (
                    mean_baselines[i] if i < len(mean_baselines) else None
                )
                nn_baselines_point: dict[int, ndarray | float] | None = (
                    {
                        kn: nn_baseline_arrays[kn][i]
                        for kn in nn_k_list
                        if i < len(nn_baseline_arrays[kn])
                    }
                    if nn_k_list
                    else None
                )
                report.add_point(
                    explanation_value=explanation,
                    actual_value=actual,
                    weight_sum=float(weight_sum),
                    feature_coords=dict(coords),
                    mean_baseline_value=mean_baseline_value,
                    nn_baseline_values=nn_baselines_point,
                )

            return report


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
