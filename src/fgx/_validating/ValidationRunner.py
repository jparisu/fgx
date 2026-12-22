"""Runner orchestrating validation configurations into reports."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy import ndarray
from pandas import DataFrame
from tqdm import tqdm

from fgx._validating.reporting import ClassificationReport, RegressionReport, Report
from fgx._validating.ValidationConfiguration import ValidationConfiguration
from fgx._validating.ValidationSuite import ValidationSuite
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import (
    BaseConfiguration,
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.mathing.localiting import Locality
from fgx.mathing.randoming import RandomGenerator, resolve_rng


class ValidationRunner:
    """Execute validation configurations and collect report objects.

    For each held-out row ``p`` the runner builds the virtual (ICE) dataset of
    the training fold with :class:`ExplanationConfiguration`, predicts it with the
    model, and reduces those predictions with the locality weights
    ``locality(p, virtual_row)`` (weighted mean, median or mode). The result
    is compared with the model's own prediction at ``p``, next to a
    mean-prediction and a nearest-neighbor baseline.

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

        The runner rebuilds the :class:`ExplanationConfiguration` from scratch for
        every fold and appends each test-point result to a report.

        Args:
            suite: A single configuration or a full suite to run.
            save_path: Optional directory where each completed report is saved
                as ``configuration_<index>.npz`` (see :meth:`Report.save`).
            verbose: When ``True``, display a ``tqdm`` progress bar over
                configurations.

        Returns:
            One report per configuration, in suite order.

        Raises:
            ValueError: If a dataset has non-numeric feature columns or a
                configuration cannot be evaluated.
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
            report = _run_configuration(configuration)
            if save_root is not None:
                report.save(save_root / f"configuration_{configuration_index}.npz")
            reports.append(report)

        return reports


def _run_configuration(configuration: ValidationConfiguration) -> Report:
    """Validate one configuration over all of its folds.

    Args:
        configuration: Configuration to run.

    Returns:
        The filled report.
    """
    report = _build_report(configuration)
    dataset_size = len(configuration.base_configuration.dataset)
    for test_indices in _split_indices(
        dataset_size, configuration.k, shuffle=configuration.shuffle, rng=configuration.rng
    ):
        train_indices = np.setdiff1d(np.arange(dataset_size, dtype=int), test_indices)
        _run_fold(configuration, report, train_indices, test_indices)
    return report


def _run_fold(
    configuration: ValidationConfiguration,
    report: Report,
    train_indices: ndarray,
    test_indices: ndarray,
) -> None:
    """Evaluate every held-out row of one fold and add it to the report.

    Args:
        configuration: Configuration being run.
        report: Report receiving the points.
        train_indices: Rows the explanation is built from.
        test_indices: Held-out rows.
    """
    base_configuration = configuration.base_configuration
    fold_base_configuration = _subset_base_configuration(base_configuration, train_indices)
    locality = _resolve_locality(configuration.locality, fold_base_configuration)
    class_names = fold_base_configuration.classes()

    # The runner weighs whole rows with its own locality, so the configuration
    # only builds the virtual dataset and needs no locality.
    explanation_configuration = ExplanationConfiguration(
        base_configuration=fold_base_configuration,
        feature_configurations=configuration.feature_configurations,
        locality_configurations={},
    )
    virtual_dataframe = explanation_configuration.virtual_dataframe()
    predictions = fold_base_configuration.predict(
        _model_input(virtual_dataframe, fold_base_configuration.dataset)
    )
    virtual_rows = _numeric_array(virtual_dataframe)
    mean_baseline = _compute_mean_baseline(fold_base_configuration, class_names)
    train_predictions = fold_base_configuration.get_real_predictions()
    normalization = _normalized_training_rows(_numeric_array(fold_base_configuration.dataset))
    study_features = [feature.study_feature for feature in configuration.feature_configurations]

    for test_index in test_indices.tolist():
        point_array = _dataset_row_as_array(base_configuration.dataset, test_index)
        weights = np.asarray(locality.localities(point_array, virtual_rows), dtype=float)
        actual_value = _prediction_vector(
            base_configuration.predict(
                _single_row_dataset_input(base_configuration.dataset, test_index)
            ),
            class_names=base_configuration.classes(),
        )
        report.add_point(
            explanation_value=_weighted_explanation(
                predictions=predictions,
                weights=weights,
                class_names=class_names,
                statistic=configuration.statistic,
            ),
            actual_value=actual_value,
            weight_sum=float(np.sum(weights)),
            feature_coords=_feature_coordinates(
                base_configuration=base_configuration,
                row_index=test_index,
                feature_names=study_features,
            ),
            mean_baseline_value=mean_baseline,
            nn_baseline_values={
                kn: _compute_nn_baseline(
                    normalization, train_predictions, point_array, kn, class_names
                )
                for kn in configuration.nn_k_values
            },
        )


def _build_report(configuration: ValidationConfiguration) -> Report:
    """Return the report type matching the base configuration subtype."""
    base_configuration = configuration.base_configuration
    if isinstance(base_configuration, ClassificationBaseConfiguration):
        return ClassificationReport(configuration)
    if isinstance(base_configuration, RegressionBaseConfiguration):
        return RegressionReport(configuration)
    raise ValueError("Unsupported BaseConfiguration subtype for report dispatch")


def _split_indices(
    dataset_size: int,
    k: int,
    *,
    shuffle: bool = False,
    rng: RandomGenerator | int | None = None,
) -> list[np.ndarray]:
    """Return held-out indices per fold, with ``k=-1`` mapped to LOO.

    Args:
        dataset_size: Number of rows.
        k: Number of folds, or ``-1`` for leave-one-out.
        shuffle: Permute the rows with ``rng`` before the k-fold split.
            Leave-one-out is never shuffled.
        rng: Random source of the permutation (see
            :func:`~fgx.mathing.randoming.resolve_rng`).

    Returns:
        Sorted held-out indices of every non-empty fold.
    """
    indices = np.arange(dataset_size, dtype=int)
    if k == -1:
        return [np.asarray([index], dtype=int) for index in indices.tolist()]

    if shuffle:
        indices = np.asarray(resolve_rng(rng).permutation(dataset_size), dtype=int)
    return [np.sort(fold) for fold in np.array_split(indices, k) if fold.size > 0]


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


def _model_input(virtual_dataframe: DataFrame, dataset: DataFrame | ndarray) -> DataFrame | ndarray:
    """Return the virtual rows in the input type the model was configured with.

    Args:
        virtual_dataframe: Virtual (ICE) dataset of the fold.
        dataset: Reference dataset of the base configuration.

    Returns:
        The dataframe for dataframe datasets, its values for array datasets.
    """
    if isinstance(dataset, DataFrame):
        return virtual_dataframe
    return virtual_dataframe.to_numpy()


def _numeric_array(dataset: DataFrame | ndarray) -> ndarray:
    """Return a dataset as a two-dimensional float array.

    Args:
        dataset: Dataframe or array.

    Returns:
        Float array of shape ``(n, d)``.

    Raises:
        ValueError: If a column is not numeric.
    """
    try:
        if isinstance(dataset, DataFrame):
            array = np.asarray(dataset.to_numpy(dtype=float), dtype=float)
        else:
            array = np.asarray(dataset, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "validation needs numeric feature columns: encode categorical columns "
            "as numbers before validating"
        ) from error
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array


def _weighted_explanation(
    predictions: dict[str, ndarray],
    weights: ndarray,
    class_names: list[str],
    statistic: str,
) -> ndarray | float:
    """Reduce weighted predictions to one scalar per class.

    Args:
        predictions: Predictions of every virtual row, by class.
        weights: Locality weight of every virtual row.
        class_names: Classes to reduce, in order.
        statistic: ``"mean"``, ``"median"`` or ``"mode"``.

    Returns:
        A float for a single output, otherwise one value per class.
    """
    reduced = np.asarray(
        [
            _reduce_statistic(
                values=np.asarray(predictions[class_name], dtype=float).reshape(-1),
                weights=weights,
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
    """Return one dataset row as a numeric ndarray.

    Raises:
        ValueError: If the row has a non-numeric value.
    """
    if isinstance(dataset, DataFrame):
        return _numeric_array(dataset.iloc[[row_index]]).reshape(-1)
    return _numeric_array(np.asarray(dataset)[[row_index]]).reshape(-1)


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


def _normalized_training_rows(train_array: ndarray) -> tuple[ndarray, ndarray, ndarray]:
    """Min-max normalize the training rows of one fold for the neighbor baseline.

    Args:
        train_array: Training rows, shape ``(n, d)``.

    Returns:
        The normalized rows, the column minimums and the column scales
        (ranges, with ``1`` for constant columns).
    """
    minimum = train_array.min(axis=0)
    feature_range = train_array.max(axis=0) - minimum
    scale = np.where(feature_range == 0.0, 1.0, feature_range)
    return (train_array - minimum) / scale, minimum, scale


def _compute_nn_baseline(
    normalization: tuple[ndarray, ndarray, ndarray],
    train_predictions: dict[str, ndarray],
    test_point: ndarray,
    k: int,
    class_names: list[str],
) -> ndarray | float:
    """Return the mean prediction of the ``k`` nearest training rows of one test point.

    Distances are euclidean between min-max normalized rows (training
    statistics).

    Args:
        normalization: Output of :func:`_normalized_training_rows`.
        train_predictions: Predictions of the training rows, by class.
        test_point: Held-out row.
        k: Number of neighbors (capped at the number of training rows).
        class_names: Classes to average, in order.

    Returns:
        A float for a single output, otherwise one value per class.
    """
    normalized_train, minimum, scale = normalization
    normalized_test = (test_point.reshape(1, -1) - minimum) / scale
    distances = np.sqrt(np.sum((normalized_train - normalized_test) ** 2, axis=1))
    nn_indices = np.argsort(distances, kind="stable")[: min(k, len(distances))]
    values = np.asarray(
        [
            float(np.mean(np.asarray(train_predictions[class_name])[nn_indices]))
            for class_name in class_names
        ],
        dtype=float,
    )
    if values.size == 1:
        return float(values[0])
    return values


def _feature_coordinates(
    base_configuration: BaseConfiguration,
    row_index: int,
    feature_names: list[str],
) -> dict[str, Any]:
    """Return the values of the studied features at one dataset row.

    Args:
        base_configuration: Configuration whose dataset holds the row.
        row_index: Row position.
        feature_names: Studied feature names.

    Returns:
        Mapping from studied feature to its value at the row.
    """
    dataset = base_configuration.dataset
    if isinstance(dataset, DataFrame):
        row = dataset.iloc[row_index]
        return {feature_name: row[feature_name] for feature_name in feature_names}

    row = np.asarray(dataset).reshape(len(dataset), -1)[row_index]
    columns = base_configuration.features()
    return {feature_name: row[columns.index(feature_name)] for feature_name in feature_names}
