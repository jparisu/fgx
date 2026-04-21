"""Iris dataset asset backed by sklearn datasets."""

from __future__ import annotations

from sklearn.datasets import load_iris

from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset


class IrisDatasetAsset(ClassificationDatasetAsset):
    """Load the iris classification dataset."""

    def __init__(self) -> None:
        dataset = load_iris(as_frame=True)
        super().__init__(
            feature_data=dataset.data,
            target_data=dataset.target,
            target_name="target",
            dataset_name="iris",
            class_names=[str(name) for name in dataset.target_names.tolist()],
        )
