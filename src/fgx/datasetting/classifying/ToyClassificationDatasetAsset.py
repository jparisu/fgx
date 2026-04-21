"""Synthetic toy classification dataset asset."""

from __future__ import annotations

from pandas import DataFrame, Series
from sklearn.datasets import make_classification

from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset


class ToyClassificationDatasetAsset(ClassificationDatasetAsset):
    """Generate a small synthetic classification dataset."""

    def __init__(
        self,
        n_samples: int = 120,
        n_features: int = 4,
        n_classes: int = 3,
        random_state: int | None = 42,
    ) -> None:
        if n_samples <= 0:
            raise ValueError("n_samples must be greater than zero")
        if n_features <= 0:
            raise ValueError("n_features must be greater than zero")
        if n_classes <= 1:
            raise ValueError("n_classes must be greater than one")

        informative = min(n_features, max(2, n_classes))
        features, targets = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=informative,
            n_redundant=0,
            n_repeated=0,
            n_classes=n_classes,
            n_clusters_per_class=1,
            random_state=random_state,
        )
        feature_frame = DataFrame(
            features,
            columns=[f"feature_{index}" for index in range(n_features)],
        )
        target_series = Series(targets, name="target")
        super().__init__(
            feature_data=feature_frame,
            target_data=target_series,
            target_name="target",
            dataset_name="toy_classification",
            class_names=[f"class_{index}" for index in range(n_classes)],
        )
