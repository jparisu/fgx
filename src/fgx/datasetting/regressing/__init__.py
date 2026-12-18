"""Regression dataset assets for datasetting."""

from fgx.datasetting.regressing.BikeSharingDatasetAsset import BikeSharingDatasetAsset
from fgx.datasetting.regressing.DiabetesDatasetAsset import DiabetesDatasetAsset
from fgx.datasetting.regressing.RegressionDatasetAsset import RegressionDatasetAsset
from fgx.datasetting.regressing.SyntheticRegressionDatasetAsset import (
    SyntheticRegressionDatasetAsset,
)
from fgx.datasetting.regressing.ToyRegressionDatasetAsset import ToyRegressionDatasetAsset

__all__ = [
    "RegressionDatasetAsset",
    "ToyRegressionDatasetAsset",
    "SyntheticRegressionDatasetAsset",
    "DiabetesDatasetAsset",
    "BikeSharingDatasetAsset",
]
