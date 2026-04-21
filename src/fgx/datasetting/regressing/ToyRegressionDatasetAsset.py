"""Synthetic toy regression dataset asset."""

from __future__ import annotations

from pandas import DataFrame, Series
from sklearn.datasets import make_regression

from fgx.datasetting.regressing.RegressionDatasetAsset import RegressionDatasetAsset


class ToyRegressionDatasetAsset(RegressionDatasetAsset):
    """Generate a small synthetic regression dataset."""

    def __init__(
        self,
        n_samples: int = 120,
        n_features: int = 4,
        noise: float = 1.0,
        random_state: int | None = 42,
    ) -> None:
        if n_samples <= 0:
            raise ValueError("n_samples must be greater than zero")
        if n_features <= 0:
            raise ValueError("n_features must be greater than zero")
        if noise < 0:
            raise ValueError("noise must be non-negative")

        features, target = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            noise=noise,
            random_state=random_state,
        )
        feature_frame = DataFrame(
            features,
            columns=[f"feature_{index}" for index in range(n_features)],
        )
        target_series = Series(target, name="target")
        super().__init__(
            feature_data=feature_frame,
            target_data=target_series,
            target_name="target",
            dataset_name="toy_regression",
        )
