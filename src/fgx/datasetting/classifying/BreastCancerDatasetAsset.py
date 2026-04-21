"""Breast cancer dataset asset backed by sklearn datasets."""

from __future__ import annotations

from sklearn.datasets import load_breast_cancer

from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset


class BreastCancerDatasetAsset(ClassificationDatasetAsset):
    """Load the breast cancer classification dataset."""

    def __init__(self) -> None:
        dataset = load_breast_cancer(as_frame=True)
        super().__init__(
            feature_data=dataset.data,
            target_data=dataset.target,
            target_name="target",
            dataset_name="breast_cancer",
            class_names=[str(name) for name in dataset.target_names.tolist()],
        )
