"""Wine dataset asset backed by scikit-learn's bundled copy."""

from __future__ import annotations

from typing import ClassVar

from sklearn.datasets import load_wine

from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset
from fgx.datasetting.DatasetMetadata import DatasetMetadata


class WineDatasetAsset(ClassificationDatasetAsset):
    """Chemical analysis of 178 Italian wines from three cultivars.

    Loaded offline from the copy that ships with scikit-learn
    (:func:`sklearn.datasets.load_wine`); fgx does not redistribute it.
    """

    METADATA: ClassVar[DatasetMetadata | None] = DatasetMetadata(
        name="wine",
        description=(
            "Thirteen chemical constituents of 178 wines grown in the same region of "
            "Italy by three different cultivators. Classification task: predict the "
            "cultivator."
        ),
        task="classification",
        target="target",
        source_url="https://archive.ics.uci.edu/dataset/109/wine",
        citation=(
            "Forina, M. et al. PARVUS - An Extendable Package of Programs for Data "
            "Exploration, Classification and Correlation. Institute of Pharmaceutical and "
            "Food Analysis and Technologies, Genoa, Italy. Distributed by the UCI Machine "
            "Learning Repository."
        ),
        license="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        changes="Loaded from scikit-learn. The target holds the class codes 0-2.",
    )

    def __init__(self) -> None:
        """Load the dataset from scikit-learn."""
        dataset = load_wine(as_frame=True)
        super().__init__(
            feature_data=dataset.data,
            target_data=dataset.target,
            target_name="target",
            dataset_name="wine",
            class_names=[str(name) for name in dataset.target_names.tolist()],
        )
