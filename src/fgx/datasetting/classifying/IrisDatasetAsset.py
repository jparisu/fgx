"""Iris dataset asset backed by scikit-learn's bundled copy."""

from __future__ import annotations

from typing import ClassVar

from sklearn.datasets import load_iris

from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset
from fgx.datasetting.DatasetMetadata import DatasetMetadata


class IrisDatasetAsset(ClassificationDatasetAsset):
    """Fisher's iris flowers: 150 samples, 4 measurements, 3 species.

    Loaded offline from the copy that ships with scikit-learn
    (:func:`sklearn.datasets.load_iris`); fgx does not redistribute it.
    """

    METADATA: ClassVar[DatasetMetadata | None] = DatasetMetadata(
        name="iris",
        description=(
            "Sepal and petal length and width of 150 iris flowers of three species "
            "(setosa, versicolor, virginica), 50 per species. Classification task: "
            "predict the species."
        ),
        task="classification",
        target="target",
        source_url="https://archive.ics.uci.edu/dataset/53/iris",
        citation=(
            "Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. "
            "Annals of Eugenics, 7(2), 179-188."
        ),
        license="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        changes=(
            "Loaded from scikit-learn, whose copy follows Fisher's paper and differs from "
            "the UCI file in two data points. The target holds the class codes 0-2."
        ),
    )

    def __init__(self) -> None:
        """Load the dataset from scikit-learn."""
        dataset = load_iris(as_frame=True)
        super().__init__(
            feature_data=dataset.data,
            target_data=dataset.target,
            target_name="target",
            dataset_name="iris",
            class_names=[str(name) for name in dataset.target_names.tolist()],
        )
