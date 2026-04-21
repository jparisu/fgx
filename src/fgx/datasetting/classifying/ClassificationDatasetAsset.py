"""Classification-specialized dataset asset base class."""

from __future__ import annotations

from pandas import DataFrame, Series

from fgx.datasetting.DatasetAsset import DatasetAsset


class ClassificationDatasetAsset(DatasetAsset):
    """Base class for classification dataset assets."""

    def __init__(
        self,
        feature_data: DataFrame,
        target_data: Series,
        *,
        target_name: str,
        dataset_name: str,
        class_names: list[str] | None = None,
    ) -> None:
        super().__init__(
            feature_data=feature_data,
            target_data=target_data,
            problem="classification",
            target_name=target_name,
            dataset_name=dataset_name,
        )
        self._class_names = class_names

    def class_names(self) -> list[str] | None:
        """Return known class names when available."""
        if self._class_names is None:
            return None
        return list(self._class_names)
