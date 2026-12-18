"""Common pandas-backed dataset interface for datasetting."""

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from pandas import DataFrame, Series

from fgx.datasetting._shared import is_categorical_column
from fgx.datasetting.DatasetMetadata import DatasetMetadata


class DatasetAsset:
    """Represent one supervised dataset with feature and target accessors.

    Subclasses describe a known dataset and set the class attribute
    :attr:`METADATA` (credits, license, categorical and cyclic features).
    A plain :class:`DatasetAsset` built from user data has no class metadata;
    :meth:`metadata` then describes it from its own columns.

    Args:
        feature_data: Input features, one column per feature.
        target_data: Supervised target, aligned with ``feature_data``.
        problem: ``"classification"`` or ``"regression"``.
        target_name: Name of the target column.
        dataset_name: Short dataset identifier.

    Raises:
        ValueError: If ``problem`` is unknown, the row counts differ, or a
            name is empty.
    """

    METADATA: ClassVar[DatasetMetadata | None] = None

    def __init__(
        self,
        feature_data: DataFrame,
        target_data: Series,
        *,
        problem: str,
        target_name: str,
        dataset_name: str,
    ) -> None:
        """Initialize the asset (see the class docstring)."""
        if problem not in {"classification", "regression"}:
            raise ValueError("problem must be 'classification' or 'regression'")
        if len(feature_data) != len(target_data):
            raise ValueError("feature_data and target_data must have the same row count")
        if target_name == "":
            raise ValueError("target_name must not be empty")
        if dataset_name == "":
            raise ValueError("dataset_name must not be empty")

        self._feature_data = feature_data.copy()
        self._target_data = target_data.copy()
        self._problem = problem
        self._target_name = target_name
        self._dataset_name = dataset_name

    def feature_dataframe(self) -> DataFrame:
        """Return the input-feature dataframe.

        Returns:
            A copy of the feature columns.
        """
        return self._feature_data.copy()

    def target_series(self) -> Series:
        """Return the supervised target series.

        Returns:
            A copy of the target, named after :meth:`target_column`.
        """
        series = self._target_data.copy()
        series.name = self._target_name
        return series

    def full_dataframe(self) -> DataFrame:
        """Return features plus target column.

        Returns:
            A copy of the features with the target appended as the last column.
        """
        dataframe = self._feature_data.copy()
        dataframe[self._target_name] = self.target_series()
        return dataframe

    def columns(self) -> list[str]:
        """Return feature-column names only.

        Returns:
            Feature column names, in dataframe order.
        """
        return [str(column) for column in self._feature_data.columns]

    def target_column(self) -> str:
        """Return target column name.

        Returns:
            The target column name.
        """
        return self._target_name

    def problem_type(self) -> str:
        """Return problem type label.

        Returns:
            ``"classification"`` or ``"regression"``.
        """
        return self._problem

    def name(self) -> str:
        """Return dataset name.

        Returns:
            The short dataset identifier.
        """
        return self._dataset_name

    def metadata(self) -> DatasetMetadata:
        """Return the metadata of this asset instance.

        The class :attr:`METADATA` provides the credits. The column fields are
        adapted to the columns this instance actually has: declared categorical
        and cyclic features that are not feature columns are left out, a
        declared cyclic feature is kept only when its column is numeric, and
        every non-numeric feature column (strings, categories, booleans) is
        reported as categorical.

        Returns:
            The instance metadata. ``name``, ``task`` and ``target`` always
            match :meth:`name`, :meth:`problem_type` and :meth:`target_column`.
        """
        columns = self.columns()
        base = type(self).METADATA or DatasetMetadata(
            name=self._dataset_name,
            description="",
            task=self._problem,
            target=self._target_name,
        )
        cyclic = {
            feature: period
            for feature, period in base.cyclic_features.items()
            if feature in columns and not is_categorical_column(self._feature_data[feature])
        }
        declared = [feature for feature in base.categorical_features if feature in columns]
        detected = [
            column
            for column in columns
            if column not in declared
            and column not in cyclic
            and is_categorical_column(self._feature_data[column])
        ]
        return replace(
            base,
            name=self._dataset_name,
            task=self._problem,
            target=self._target_name,
            categorical_features=tuple(declared + detected),
            cyclic_features=cyclic,
        )
