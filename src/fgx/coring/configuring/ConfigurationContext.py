"""Context object that combines base and feature configurations."""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np
from pandas import CategoricalDtype, DataFrame, Series

from fgx.coring.configuring._shared import column_label
from fgx.coring.configuring.basing import BaseConfiguration
from fgx.coring.configuring.featuring import FeatureConfiguration
from fgx.mathing.dataholding import Grid, HyperPlane

_DATASET_AXIS_KEY = "dataset_index"


class ConfigurationContext:
    """Combine base and feature configurations to build a virtual dataset.

    The context expands the reference dataset into every combination of studied
    feature values (the paper's ``x_S`` grid), preserving the original row
    values for all non-studied features (``x_C^(i)``). Each virtual row is
    therefore one ICE point ``(x_S, x_C^(i))`` of paper Eq. (2). The tabular
    expansion is reused to derive a matching :class:`Grid` and grid-aligned
    model predictions.

    Configurations are immutable after construction, so the virtual dataset and
    the grid are built once and cached. Non-studied columns keep their original
    dtype (strings included) and reach the model untouched.
    """

    def __init__(
        self,
        base_configuration: BaseConfiguration,
        feature_configurations: Sequence[FeatureConfiguration] | None = None,
    ) -> None:
        """Initialize the configuration context.

        Args:
            base_configuration: Base model-and-dataset configuration.
            feature_configurations: Ordered feature configurations describing
                which features are studied (the set ``S``) and which candidate
                values to use. ``None`` (default) studies no feature.

        Raises:
            TypeError: If an entry of ``feature_configurations`` is not a
                :class:`FeatureConfiguration`.
            ValueError: If any studied feature is missing from the base
                configuration dataset or is configured more than once.
        """
        configurations = [] if feature_configurations is None else list(feature_configurations)
        available_features = set(base_configuration.features())
        seen: set[str] = set()
        for feature_configuration in configurations:
            if not isinstance(feature_configuration, FeatureConfiguration):
                raise TypeError("feature_configurations must contain FeatureConfiguration objects")
            feature = feature_configuration.study_feature
            if feature not in available_features:
                raise ValueError(f"Feature '{feature}' is missing from the base configuration")
            if feature in seen:
                raise ValueError(f"Feature '{feature}' is configured more than once")
            seen.add(feature)

        self.base_configuration = base_configuration
        self.feature_configurations = configurations
        self._reference_frame: DataFrame | None = None
        self._virtual_frame: DataFrame | None = None
        self._grid: Grid | None = None

    def features_to_study(self) -> list[str]:
        """Return the configured study-feature names in their configured order.

        Returns:
            The names of the studied features ``S``.
        """
        return [
            feature_configuration.study_feature
            for feature_configuration in self.feature_configurations
        ]

    def non_study_features(self) -> list[str]:
        """Return the base-configuration features not marked for study.

        Returns:
            The names of the complement features ``C``, in dataset order.
        """
        studied_features = set(self.features_to_study())
        return [
            feature
            for feature in self.base_configuration.features()
            if feature not in studied_features
        ]

    def reference_dataframe(self) -> DataFrame:
        """Return the reference dataset as a DataFrame with stable feature names.

        A NumPy dataset is wrapped with the column names of
        :meth:`BaseConfiguration.features`.

        Returns:
            A copy of the reference dataset.
        """
        return self._reference().copy()

    def virtual_dataframe(self) -> DataFrame:
        """Return the expanded virtual dataset used for prediction generation.

        Each study-feature value combination produces one full copy of the
        reference dataset, with studied columns overwritten by the combination
        values while non-studied columns keep their original row values. Rows
        are ordered like the grid of :meth:`get_grid`: combinations in
        row-major order of the configured features, and the reference rows
        fastest. The expansion is built once (vectorized) and cached.

        Returns:
            A copy of the cached virtual dataset, so callers may modify it.
        """
        return self._virtual().copy()

    def get_grid(self) -> Grid:
        """Return the grid matching the virtual dataset expansion order.

        Grid axes follow the configured study-feature order, and the final axis
        is ``"dataset_index"`` for the original reference-row position. The
        grid is built once and the same instance is returned on every call.

        Returns:
            The cached grid of shape ``(len(values_1), ..., len(values_k), N)``.
        """
        if self._grid is None:
            axes: dict[Hashable, np.ndarray] = {
                feature_configuration.study_feature: feature_configuration.feature_values
                for feature_configuration in self.feature_configurations
            }
            dataset_index = np.arange(len(self._reference()), dtype=int)
            dataset_index.setflags(write=False)
            axes[_DATASET_AXIS_KEY] = dataset_index
            self._grid = Grid(axes)
        return self._grid

    def get_grid_predictions(self) -> HyperPlane:
        """Return grid-aligned predictions for the virtual dataset.

        The model is called once on the whole virtual dataset (a copy, so the
        model may modify its input). Each grid cell stores a dictionary
        mapping every class name of :meth:`BaseConfiguration.classes` to the
        prediction ``f(x_S, x_C^(i))`` of that cell.

        Returns:
            A hyperplane over :meth:`get_grid` with one dictionary per cell.

        Raises:
            ValueError: If the model output does not have one prediction per
                virtual row.
        """
        grid = self.get_grid()
        virtual_dataframe = self._virtual()
        if isinstance(self.base_configuration.dataset, DataFrame):
            prediction_input: DataFrame | np.ndarray = virtual_dataframe.copy()
        else:
            prediction_input = virtual_dataframe.to_numpy()

        predictions_by_class = self.base_configuration.predict(prediction_input)
        grid_shape = grid.shape()
        flat_size = int(np.prod(grid_shape))

        class_names = list(predictions_by_class.keys())
        class_columns: list[list[object]] = []
        for class_name, values in predictions_by_class.items():
            class_values = np.asarray(values)
            if class_values.size != flat_size:
                raise ValueError(
                    f"Predictions for class '{class_name}' have size {class_values.size}, "
                    f"expected {flat_size}"
                )
            class_columns.append(_to_python_list(class_values.reshape(-1)))

        cells = np.empty(flat_size, dtype=object)
        rows = zip(*class_columns, strict=True)
        cells[:] = [dict(zip(class_names, row, strict=True)) for row in rows]
        return HyperPlane(grid, cells.reshape(grid_shape))

    def _reference(self) -> DataFrame:
        """Return the cached reference DataFrame (not a copy)."""
        if self._reference_frame is None:
            dataset = self.base_configuration.dataset
            if isinstance(dataset, DataFrame):
                self._reference_frame = dataset.copy()
            else:
                array_dataset = np.asarray(dataset)
                if array_dataset.ndim == 1:
                    array_dataset = array_dataset.reshape(-1, 1)
                self._reference_frame = DataFrame(
                    array_dataset, columns=self.base_configuration.features()
                )
        return self._reference_frame

    def _virtual(self) -> DataFrame:
        """Return the cached virtual DataFrame (not a copy)."""
        if self._virtual_frame is None:
            self._virtual_frame = self._build_virtual()
        return self._virtual_frame

    def _build_virtual(self) -> DataFrame:
        """Build the virtual dataset with vectorized row repetition."""
        reference = self._reference()
        if len(self.feature_configurations) == 0:
            return reference.copy()

        n_rows = len(reference)
        value_shape = tuple(
            len(feature_configuration.feature_values)
            for feature_configuration in self.feature_configurations
        )
        n_combinations = int(np.prod(value_shape))
        frame = reference.iloc[np.tile(np.arange(n_rows), n_combinations)].reset_index(drop=True)

        combination_indices = np.indices(value_shape).reshape(len(value_shape), -1)
        for axis, feature_configuration in enumerate(self.feature_configurations):
            positions = np.repeat(combination_indices[axis], n_rows)
            values = np.asarray(feature_configuration.feature_values)[positions]
            label = column_label(reference, feature_configuration.study_feature)
            frame[label] = _column_like(values, reference[label])
        return frame


def _column_like(values: np.ndarray, original: Series) -> np.ndarray | Series:
    """Return ``values`` keeping the ``category`` dtype of ``original`` when possible."""
    dtype = original.dtype
    if isinstance(dtype, CategoricalDtype):
        series = Series(values, dtype=object)
        if bool(series.isin(dtype.categories).all()):
            return series.astype(dtype)
    return values


def _to_python_list(values: np.ndarray) -> list[object]:
    """Return ``values`` as a list of Python scalars (``item()`` where available)."""
    if values.dtype != object:
        return list(values.tolist())
    return [_to_python_scalar(value) for value in values]


def _to_python_scalar(value: object) -> object:
    """Return a Python scalar when the value exposes ``item()``."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return value
    return value
