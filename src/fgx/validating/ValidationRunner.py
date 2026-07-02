"""Runner orchestrating validation configurations into reports."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy import ndarray
from pandas import DataFrame
from tqdm import tqdm

from fgx.coring import LocalityContext, PredictionContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import (
    BaseConfiguration,
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.mathing.dataholding import HyperPlane
from fgx.mathing.localiting import Locality
from fgx.validating.reporting import ClassificationReport, RegressionReport, Report
from fgx.validating.ValidationConfiguration import ValidationConfiguration
from fgx.validating.ValidationSuite import ValidationSuite


class ValidationRunner:
    """Execute validation configurations and collect report objects.

    For each fold, locality resolution supports both direct instances and
    factory callables provided in :class:`ValidationConfiguration`: if
    ``configuration.locality`` is callable, the runner invokes it with the
    fold-specific base configuration to obtain the concrete locality instance.

    Known limitation:
        Multi-feature LOO runs are typically manageable because each fold has
        one held-out point. For non-LOO runs with multiple studied features,
        the current dense-grid construction can grow quickly and become
        unnecessarily expensive. This behavior is intentionally preserved for
        correctness-first execution and should be redesigned in future work.
    """

    def run(
        self,
        suite: ValidationSuite | ValidationConfiguration,
        save_path: Path | None = None,
        verbose: bool = False,
    ) -> list[Report]:
        """Run validation for a suite or a single configuration.

        The runner rebuilds :class:`ConfigurationContext`,
        :class:`LocalityContext`, and :class:`PredictionContext` from scratch
        for every fold and appends each test-point result to a report.

        Args:
            suite: A single configuration or a full suite to run.
            save_path: Optional directory to persist each report as a ``.npz``
                file.
            verbose: When ``True``, display a ``tqdm`` progress bar over
                configurations.
        """
        configurations: Iterator[ValidationConfiguration]
        if isinstance(suite, ValidationConfiguration):
            configurations = iter((suite,))
            total = 1
        else:
            configurations = iter(suite)
            total = len(suite)

        reports: list[Report] = []
        save_root = Path(save_path) if save_path is not None else None
        if save_root is not None:
            save_root.mkdir(parents=True, exist_ok=True)

        progress = tqdm(configurations, total=total, disable=not verbose)
        for configuration_index, configuration in enumerate(progress):
            report = _build_report(configuration)
            for fold_index, test_indices in enumerate(
                _split_indices(len(configuration.base_configuration.dataset), configuration.k)
            ):
                train_indices = np.setdiff1d(
                    np.arange(len(configuration.base_configuration.dataset), dtype=int),
                    test_indices,
                )

                fold_base_configuration = _subset_base_configuration(
                    configuration.base_configuration,
                    train_indices,
                )
                concrete_locality = _resolve_locality(
                    configuration.locality,
                    fold_base_configuration,
                )

                configuration_context = ConfigurationContext(
                    base_configuration=fold_base_configuration,
                    feature_configurations=configuration.feature_configurations,
                )
                locality_context = LocalityContext(configuration_context)
                locality_name = "validation_locality"
                locality_context.register(locality_name, concrete_locality)
                prediction_context = PredictionContext(configuration_context)

                predictions = prediction_context.predictions()
                mean_baseline = _compute_mean_baseline(
                    fold_base_configuration,
                    fold_base_configuration.classes(),
                )
                train_predictions = fold_base_configuration.get_real_predictions()

                for test_index in test_indices.tolist():
                    point_array = _dataset_row_as_array(
                        configuration.base_configuration.dataset,
                        test_index,
                    )
                    weights = locality_context.weights(locality_name, point_array)
                    weight_sum = float(np.sum(np.asarray(weights._values, dtype=float)))

                    explanation_value = _weighted_explanation(
                        predictions=predictions,
                        weights=weights,
                        class_names=fold_base_configuration.classes(),
                        statistic=configuration.statistic,
                    )
                    actual_value = _prediction_vector(
                        configuration.base_configuration.predict(
                            _single_row_dataset_input(
                                configuration.base_configuration.dataset,
                                test_index,
                            )
                        ),
                        class_names=configuration.base_configuration.classes(),
                    )
                    feature_coords = _feature_coordinates(
                        dataset=configuration.base_configuration.dataset,
                        row_index=test_index,
                        feature_names=[
                            feature_configuration.study_feature
                            for feature_configuration in configuration.feature_configurations
                        ],
                    )
                    nn_baselines = {
                        kn: _compute_nn_baseline(
                            fold_base_configuration.dataset,
                            train_predictions,
                            point_array,
                            kn,
                            fold_base_configuration.classes(),
                        )
                        for kn in configuration.nn_k_values
                    }

                    report.add_point(
                        explanation_value=explanation_value,
                        actual_value=actual_value,
                        weight_sum=weight_sum,
                        feature_coords=feature_coords,
                        mean_baseline_value=mean_baseline,
                        nn_baseline_values=nn_baselines,
                    )

                if save_root is not None:
                    report_path = (
                        save_root / f"configuration_{configuration_index}_fold_{fold_index}.npz"
                    )
                    report.save(report_path)

            reports.append(report)

        return reports


def _build_report(configuration: ValidationConfiguration) -> Report:
    """Return the report type matching the base configuration subtype."""
    base_configuration = configuration.base_configuration
    if isinstance(base_configuration, ClassificationBaseConfiguration):
        return ClassificationReport(configuration)
    if isinstance(base_configuration, RegressionBaseConfiguration):
        return RegressionReport(configuration)
    raise ValueError("Unsupported BaseConfiguration subtype for report dispatch")


def _split_indices(dataset_size: int, k: int) -> list[np.ndarray]:
    """Return held-out indices per fold, with ``k=-1`` mapped to LOO."""
    indices = np.arange(dataset_size, dtype=int)
    if k == -1:
        return [np.asarray([index], dtype=int) for index in indices.tolist()]

    return [fold for fold in np.array_split(indices, k) if fold.size > 0]


def _subset_base_configuration(
    base_configuration: BaseConfiguration,
    train_indices: ndarray,
) -> BaseConfiguration:
    """Build a fold-specific base configuration with a training subset."""
    dataset = base_configuration.dataset
    if isinstance(dataset, DataFrame):
        train_dataset: DataFrame | ndarray = dataset.iloc[train_indices].reset_index(drop=True)
    else:
        train_dataset = np.asarray(dataset)[train_indices]

    if isinstance(base_configuration, ClassificationBaseConfiguration):
        return ClassificationBaseConfiguration(
            model=base_configuration.model,
            dataset=train_dataset,
            class_names=base_configuration.classes(),
        )
    if isinstance(base_configuration, RegressionBaseConfiguration):
        return RegressionBaseConfiguration(
            model=base_configuration.model,
            dataset=train_dataset,
        )

    raise ValueError("Unsupported BaseConfiguration subtype for fold construction")


def _resolve_locality(
    locality_or_factory: Locality | Callable[[BaseConfiguration], Locality],
    base_configuration: BaseConfiguration,
) -> Locality:
    """Resolve a concrete locality instance for the given fold configuration."""
    if isinstance(locality_or_factory, Locality):
        return locality_or_factory

    return locality_or_factory(base_configuration)


def _weighted_explanation(
    predictions: HyperPlane,
    weights: HyperPlane,
    class_names: list[str],
    statistic: str,
) -> ndarray | float:
    """Reduce weighted predictions to one scalar per class."""
    prediction_values = np.asarray(predictions._values, dtype=object).reshape(-1)
    weight_values = np.asarray(weights._values, dtype=float).reshape(-1)
    reduced = np.asarray(
        [
            _reduce_statistic(
                values=np.asarray([point[class_name] for point in prediction_values], dtype=float),
                weights=weight_values,
                statistic=statistic,
            )
            for class_name in class_names
        ],
        dtype=float,
    )

    if reduced.size == 1:
        return float(reduced[0])
    return reduced


def _reduce_statistic(values: ndarray, weights: ndarray, statistic: str) -> float:
    """Return weighted mean, median, or mode for one class value vector."""
    if statistic == "mean":
        total_weight = float(np.sum(weights))
        if total_weight == 0.0:
            return float(np.mean(values))
        return float(np.average(values, weights=weights))

    if statistic == "median":
        return _weighted_median(values, weights)

    if statistic == "mode":
        return _weighted_mode(values, weights)

    raise ValueError(f"Unsupported statistic: {statistic}")


def _weighted_median(values: ndarray, weights: ndarray) -> float:
    """Return weighted median for one-dimensional values."""
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]

    cumulative = np.cumsum(sorted_weights)
    total = float(cumulative[-1]) if cumulative.size > 0 else 0.0
    if total == 0.0:
        return float(np.median(values))

    threshold = total / 2.0
    median_index = int(np.searchsorted(cumulative, threshold, side="left"))
    return float(sorted_values[median_index])


def _weighted_mode(values: ndarray, weights: ndarray) -> float:
    """Return weighted mode for one-dimensional values."""
    unique_values, inverse = np.unique(values, return_inverse=True)
    total_weights = np.zeros(len(unique_values), dtype=float)
    np.add.at(total_weights, inverse, weights)
    return float(unique_values[int(np.argmax(total_weights))])


def _prediction_vector(prediction: dict[str, ndarray], class_names: list[str]) -> ndarray | float:
    """Return scalar or class-ordered vector prediction for one test row."""
    values = np.asarray(
        [float(np.asarray(prediction[class_name]).reshape(-1)[0]) for class_name in class_names]
    )
    if values.size == 1:
        return float(values[0])
    return values


def _single_row_dataset_input(dataset: DataFrame | ndarray, row_index: int) -> DataFrame | ndarray:
    """Return one-row input preserving dataset type for model prediction."""
    if isinstance(dataset, DataFrame):
        return dataset.iloc[[row_index]]
    return np.asarray(dataset)[[row_index]]


def _dataset_row_as_array(dataset: DataFrame | ndarray, row_index: int) -> ndarray:
    """Return one dataset row as a numeric ndarray."""
    if isinstance(dataset, DataFrame):
        return np.asarray(dataset.iloc[row_index].to_numpy(dtype=float), dtype=float)
    return np.asarray(np.asarray(dataset)[row_index], dtype=float)


def _compute_mean_baseline(
    base_configuration: BaseConfiguration,
    class_names: list[str],
) -> ndarray | float:
    """Return the mean training prediction as a fold-level baseline value."""
    predictions = base_configuration.get_real_predictions()
    mean_values = np.asarray(
        [float(np.mean(predictions[class_name])) for class_name in class_names],
        dtype=float,
    )
    if mean_values.size == 1:
        return float(mean_values[0])
    return mean_values


def _compute_nn_baseline(
    train_dataset: DataFrame | ndarray,
    train_predictions: dict[str, ndarray],
    test_point: ndarray,
    k: int,
    class_names: list[str],
) -> ndarray | float:
    """Return the mean prediction of the k nearest training neighbors for one test point.

    Features are min-max normalized using training statistics before distance computation.
    """
    if isinstance(train_dataset, DataFrame):
        train_array = train_dataset.to_numpy(dtype=float)
    else:
        train_array = np.asarray(train_dataset, dtype=float)

    if train_array.ndim == 1:
        train_array = train_array.reshape(-1, 1)

    feature_min = train_array.min(axis=0)
    feature_max = train_array.max(axis=0)
    feature_range = feature_max - feature_min
    scale = np.where(feature_range == 0.0, 1.0, feature_range)

    norm_train = (train_array - feature_min) / scale
    norm_test = (test_point.reshape(1, -1) - feature_min) / scale

    distances = np.sqrt(np.sum((norm_train - norm_test) ** 2, axis=1))
    k_actual = min(k, len(distances))
    nn_indices = np.argsort(distances)[:k_actual]

    values = np.asarray(
        [float(np.mean(train_predictions[class_name][nn_indices])) for class_name in class_names],
        dtype=float,
    )
    if values.size == 1:
        return float(values[0])
    return values


def _feature_coordinates(
    dataset: DataFrame | ndarray,
    row_index: int,
    feature_names: list[str],
) -> dict[str, Any]:
    """Return feature coordinate map for one dataset row."""
    if isinstance(dataset, DataFrame):
        row = dataset.iloc[row_index]
        return {feature_name: row[feature_name] for feature_name in feature_names}

    row = np.asarray(dataset)[row_index]
    return {feature_name: row[index] for index, feature_name in enumerate(feature_names)}
