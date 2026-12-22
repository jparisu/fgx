"""Diabetes dataset asset backed by scikit-learn's bundled copy."""

from __future__ import annotations

from typing import ClassVar

from sklearn.datasets import load_diabetes

from fgx.datasetting.DatasetMetadata import DatasetMetadata
from fgx.datasetting.regressing.RegressionDatasetAsset import RegressionDatasetAsset


class DiabetesDatasetAsset(RegressionDatasetAsset):
    """Diabetes progression of 442 patients from ten baseline variables.

    Loaded offline from the copy that ships with scikit-learn
    (:func:`sklearn.datasets.load_diabetes`); fgx does not redistribute it.
    """

    METADATA: ClassVar[DatasetMetadata | None] = DatasetMetadata(
        name="diabetes",
        description=(
            "Age, sex, body mass index, average blood pressure and six blood serum "
            "measurements of 442 diabetes patients. Regression task: predict a "
            "quantitative measure of disease progression one year after baseline."
        ),
        task="regression",
        target="target",
        source_url="https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html",
        citation=(
            "Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least angle "
            "regression. Annals of Statistics, 32(2), 407-499."
        ),
        license="Distributed with scikit-learn; see the source for its terms",
        changes=(
            "Loaded from scikit-learn, whose features are mean-centered and scaled by "
            "their standard deviation times the square root of the number of samples."
        ),
    )

    def __init__(self) -> None:
        """Load the dataset from scikit-learn."""
        dataset = load_diabetes(as_frame=True)
        super().__init__(
            feature_data=dataset.data,
            target_data=dataset.target,
            target_name="target",
            dataset_name="diabetes",
        )
