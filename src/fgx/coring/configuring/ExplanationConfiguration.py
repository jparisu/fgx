"""Everything an explanation needs: model, data, studied features and localities."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping, Sequence
from types import MappingProxyType

import numpy as np
from pandas import CategoricalDtype, DataFrame, Series

from fgx.coring.configuring._shared import column_label, studied_points
from fgx.coring.configuring.basing import BaseConfiguration
from fgx.coring.configuring.featuring import FeatureConfiguration
from fgx.coring.configuring.localiting import LocalityConfiguration, default_localities
from fgx.coring.configuring.PredictionHyperPlane import PredictionHyperPlane
from fgx.mathing.dataholding import Grid, HyperPlane

_DATASET_AXIS_KEY = "dataset_index"


class ExplanationConfiguration:
    """Configure an explanation: the model and data, the studied features and the localities.

    It holds the three parts of an explanation:

    - the base configuration: the model and the reference dataset;
    - the feature configurations: the studied features ``S`` and the values
      ``x_S`` to try for each;
    - the locality configurations, by name: how close two points of the
      studied features are, the weights of paper Eq. (7). Without them, the
      three defaults of :func:`~fgx.coring.configuring.localiting.default_localities`
      (``"uniform"``, ``"marginal"`` and ``"kernel"``) are built from the
      reference dataset.

    It also expands the reference dataset into every combination of studied
    feature values (the paper's ``x_S`` grid), preserving the original row
    values for all non-studied features (``x_C^(i)``). Each virtual row is
    therefore one ICE point ``(x_S, x_C^(i))`` of paper Eq. (2). The tabular
    expansion is reused to derive a matching :class:`Grid` and grid-aligned
    model predictions.

    A configuration is immutable after construction, so the virtual dataset and
    the grid are built once and cached. Non-studied columns keep their original
    dtype (strings included) and reach the model untouched.
    """

    def __init__(
        self,
        base_configuration: BaseConfiguration,
        feature_configurations: Sequence[FeatureConfiguration] | None = None,
        locality_configurations: Mapping[str, LocalityConfiguration] | None = None,
    ) -> None:
        """Initialize the explanation configuration.

        Args:
            base_configuration: Base model-and-dataset configuration.
            feature_configurations: Ordered feature configurations describing
                which features are studied (the set ``S``) and which candidate
                values to use. ``None`` (default) studies no feature.
            locality_configurations: Localities by name. Each one must compare
                the studied features in their configured order. ``None``
                (default) builds the three defaults of
                :func:`~fgx.coring.configuring.localiting.default_localities`;
                a mapping gives exactly those localities (``{}`` gives none).

        Raises:
            TypeError: If an entry of ``feature_configurations`` is not a
                :class:`FeatureConfiguration`, a locality name is not a string
                or a locality is not a :class:`LocalityConfiguration`.
            ValueError: If any studied feature is missing from the base
                configuration dataset or is configured more than once, a
                locality compares other features (or the same ones in another
                order), or the defaults cannot be built (a studied column with
                missing or infinite values).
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
        self._reference_points: np.ndarray | None = None
        self._grid_points: np.ndarray | None = None
        if locality_configurations is None:
            locality_configurations = default_localities(self._reference(), configurations)
        self._localities = MappingProxyType(self._validated_localities(locality_configurations))

    @property
    def locality_configurations(self) -> Mapping[str, LocalityConfiguration]:
        """Return the read-only mapping of locality name to locality configuration."""
        return self._localities

    def locality(self, name: str) -> LocalityConfiguration:
        """Return the locality configuration registered under ``name``.

        Args:
            name: Locality name, e.g. ``"kernel"``.

        Returns:
            The locality configuration.

        Raises:
            KeyError: If no locality has that name; the message lists the names.
        """
        if name not in self._localities:
            raise KeyError(f"no locality named {name!r}; localities: {list(self._localities)}")
        return self._localities[name]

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

    def reference_points(self) -> np.ndarray:
        """Return the studied-feature coordinates of every reference instance.

        Row ``i`` is ``x_S^(i)``: one column per studied feature, in the
        configured order. Numerical features keep their values; categorical
        features use their category codes (``-1`` for a value that is not one
        of the configured categories). These are the points the localities
        compare.

        Returns:
            Read-only float array of shape ``(N, |S|)``, built once.

        Raises:
            ValueError: If a studied column has missing values, or a studied
                numerical column has infinite values.
        """
        if self._reference_points is None:
            self._reference_points = studied_points(self._reference(), self.feature_configurations)
        return self._reference_points

    def grid_points(self) -> np.ndarray:
        """Return the studied-feature coordinates of every grid point.

        Entry ``[j_1, ..., j_k]`` is the point ``x_S`` made of the ``j``-th
        candidate value of each studied feature, encoded like
        :meth:`reference_points`.

        Returns:
            Read-only float array of shape
            ``(len(values_1), ..., len(values_k), |S|)``, built once.
        """
        if self._grid_points is None:
            axes = [
                configuration.encode(configuration.feature_values)
                for configuration in self.feature_configurations
            ]
            if axes:
                points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).astype(float)
            else:
                points = np.empty((0,), dtype=float)
            points.setflags(write=False)
            self._grid_points = points
        return self._grid_points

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
        model may modify its input). Each grid cell holds a dictionary
        mapping every class name of :meth:`BaseConfiguration.classes` to the
        prediction ``f(x_S, x_C^(i))`` of that cell.

        Returns:
            A hyperplane over :meth:`get_grid` with one dictionary per cell.

        Raises:
            ValueError: If the model output does not have one prediction per
                virtual row.

        Warns:
            UserWarning: If the model returns NaN or infinite predictions. The
                curves are then NaN wherever such a prediction has weight.
        """
        grid = self.get_grid()
        virtual_dataframe = self._virtual()
        if isinstance(self.base_configuration.dataset, DataFrame):
            prediction_input: DataFrame | np.ndarray = virtual_dataframe.copy()
        else:
            prediction_input = virtual_dataframe.to_numpy()

        predictions_by_class = self.base_configuration.predict(prediction_input)
        predictions = PredictionHyperPlane(grid, predictions_by_class)
        _warn_about_non_finite(predictions_by_class)
        return predictions

    def _validated_localities(
        self, localities: Mapping[str, LocalityConfiguration]
    ) -> dict[str, LocalityConfiguration]:
        """Return the localities after checking each compares the studied features."""
        if not isinstance(localities, Mapping):
            raise TypeError("locality_configurations must map names to LocalityConfiguration")
        features = tuple(self.features_to_study())
        validated: dict[str, LocalityConfiguration] = {}
        for name, configuration in localities.items():
            if not isinstance(name, str):
                raise TypeError(f"locality names must be strings, got {name!r}")
            if not isinstance(configuration, LocalityConfiguration):
                raise TypeError(
                    f"locality {name!r} must be a LocalityConfiguration, "
                    f"got {type(configuration).__name__}"
                )
            if configuration.study_features != features:
                raise ValueError(
                    f"locality {name!r} compares {list(configuration.study_features)}, but the "
                    f"studied features are {list(features)} (same names, same order)"
                )
            validated[name] = configuration
        return validated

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


def _warn_about_non_finite(predictions_by_class: dict[str, np.ndarray]) -> None:
    """Warn once when the model returned NaN or infinite predictions."""
    total = 0
    non_finite = 0
    for values in predictions_by_class.values():
        array = np.asarray(values)
        total += array.size
        if array.dtype.kind in "fc":
            non_finite += array.size - int(np.count_nonzero(np.isfinite(array)))
    if non_finite:
        warnings.warn(
            f"The model returned {non_finite} non-finite predictions (NaN or infinite) "
            f"out of {total}; the curves are NaN wherever such a prediction has weight.",
            UserWarning,
            stacklevel=3,
        )
