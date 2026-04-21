"""Wine dataset asset backed by sklearn datasets."""

from __future__ import annotations

from sklearn.datasets import load_wine

from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset


class WineDatasetAsset(ClassificationDatasetAsset):
    """Load the wine classification dataset."""

    def __init__(self) -> None:
        dataset = load_wine(as_frame=True)
        super().__init__(
            feature_data=dataset.data,
            target_data=dataset.target,
            target_name="target",
            dataset_name="wine",
            class_names=[str(name) for name in dataset.target_names.tolist()],
        )
