"""Classification-specialized dataset asset base class."""

from __future__ import annotations

from pandas import DataFrame, Series

from fgx.datasetting._shared import split_target
from fgx.datasetting.DatasetAsset import DatasetAsset


class ClassificationDatasetAsset(DatasetAsset):
    """Base class for classification dataset assets.

    Args:
        feature_data: Input features, one column per feature.
        target_data: Class labels, aligned with ``feature_data``.
        target_name: Name of the target column.
        dataset_name: Short dataset identifier.
        class_names: Optional class names, in the order of the sorted class
            labels (the order scikit-learn uses for ``classes_``).

    Raises:
        ValueError: If the row counts differ or a name is empty.
    """

    def __init__(
        self,
        feature_data: DataFrame,
        target_data: Series,
        *,
        target_name: str,
        dataset_name: str,
        class_names: list[str] | None = None,
    ) -> None:
        """Initialize the asset (see the class docstring)."""
        super().__init__(
            feature_data=feature_data,
            target_data=target_data,
            problem="classification",
            target_name=target_name,
            dataset_name=dataset_name,
        )
        self._class_names = class_names

    @classmethod
    def from_dataframe(
        cls,
        frame: DataFrame,
        target: str,
        *,
        dataset_name: str = "dataset",
        class_names: list[str] | None = None,
    ) -> ClassificationDatasetAsset:
        """Build an asset from one dataframe that holds features and target.

        Args:
            frame: Dataframe with the feature columns and the target column.
            target: Name of the target column in ``frame``.
            dataset_name: Short dataset identifier.
            class_names: Optional class names (see the class docstring).

        Returns:
            A classification asset whose features are every other column.

        Raises:
            ValueError: If ``target`` is not a column of ``frame`` or it is the
                only column.
        """
        features, labels = split_target(frame, target)
        return ClassificationDatasetAsset(
            feature_data=features,
            target_data=labels,
            target_name=target,
            dataset_name=dataset_name,
            class_names=class_names,
        )

    def class_names(self) -> list[str] | None:
        """Return known class names when available.

        Returns:
            A copy of the class names, or ``None`` when they are not known.
        """
        if self._class_names is None:
            return None
        return list(self._class_names)
