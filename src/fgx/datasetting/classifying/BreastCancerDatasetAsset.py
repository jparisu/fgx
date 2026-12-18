"""Breast cancer dataset asset backed by scikit-learn's bundled copy."""

from __future__ import annotations

from typing import ClassVar

from sklearn.datasets import load_breast_cancer

from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset
from fgx.datasetting.DatasetMetadata import DatasetMetadata


class BreastCancerDatasetAsset(ClassificationDatasetAsset):
    """Breast Cancer Wisconsin (Diagnostic): 569 tumors, 30 features, 2 classes.

    Loaded offline from the copy that ships with scikit-learn
    (:func:`sklearn.datasets.load_breast_cancer`); fgx does not redistribute
    it.
    """

    METADATA: ClassVar[DatasetMetadata | None] = DatasetMetadata(
        name="breast_cancer",
        description=(
            "Thirty features computed from digitized images of fine needle aspirates of "
            "569 breast masses. Classification task: malignant or benign."
        ),
        task="classification",
        target="target",
        source_url="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        citation=(
            "Street, W. N., Wolberg, W. H. and Mangasarian, O. L. (1993). Nuclear feature "
            "extraction for breast tumor diagnosis. IS&T/SPIE 1993 International Symposium "
            "on Electronic Imaging: Science and Technology, volume 1905, 861-870."
        ),
        license="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        changes="Loaded from scikit-learn. The target holds the class codes 0-1.",
    )

    def __init__(self) -> None:
        """Load the dataset from scikit-learn."""
        dataset = load_breast_cancer(as_frame=True)
        super().__init__(
            feature_data=dataset.data,
            target_data=dataset.target,
            target_name="target",
            dataset_name="breast_cancer",
            class_names=[str(name) for name in dataset.target_names.tolist()],
        )
