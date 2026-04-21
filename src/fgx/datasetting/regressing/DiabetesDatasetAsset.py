"""Diabetes dataset asset backed by sklearn datasets."""

from __future__ import annotations

from sklearn.datasets import load_diabetes

from fgx.datasetting.regressing.RegressionDatasetAsset import RegressionDatasetAsset


class DiabetesDatasetAsset(RegressionDatasetAsset):
    """Load the diabetes regression dataset."""

    def __init__(self) -> None:
        dataset = load_diabetes(as_frame=True)
        super().__init__(
            feature_data=dataset.data,
            target_data=dataset.target,
            target_name="target",
            dataset_name="diabetes",
        )
