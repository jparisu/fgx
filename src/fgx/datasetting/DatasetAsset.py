"""Common pandas-backed dataset interface for datasetting."""

from __future__ import annotations

from pandas import DataFrame, Series


class DatasetAsset:
    """Represent one supervised dataset with feature and target accessors."""

    def __init__(
        self,
        feature_data: DataFrame,
        target_data: Series,
        *,
        problem: str,
        target_name: str,
        dataset_name: str,
    ) -> None:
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
        """Return the input-feature dataframe."""
        return self._feature_data.copy()

    def target_series(self) -> Series:
        """Return the supervised target series."""
        series = self._target_data.copy()
        series.name = self._target_name
        return series

    def full_dataframe(self) -> DataFrame:
        """Return features plus target column."""
        dataframe = self._feature_data.copy()
        dataframe[self._target_name] = self.target_series()
        return dataframe

    def columns(self) -> list[str]:
        """Return feature-column names only."""
        return [str(column) for column in self._feature_data.columns]

    def target_column(self) -> str:
        """Return target column name."""
        return self._target_name

    def problem_type(self) -> str:
        """Return problem type label."""
        return self._problem

    def name(self) -> str:
        """Return dataset name."""
        return self._dataset_name
