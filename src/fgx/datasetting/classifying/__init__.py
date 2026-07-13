"""Classification dataset assets for datasetting."""

from fgx.datasetting.classifying.BreastCancerDatasetAsset import BreastCancerDatasetAsset
from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset
from fgx.datasetting.classifying.IrisDatasetAsset import IrisDatasetAsset
from fgx.datasetting.classifying.PenguinsDatasetAsset import PenguinsDatasetAsset
from fgx.datasetting.classifying.ToyClassificationDatasetAsset import ToyClassificationDatasetAsset
from fgx.datasetting.classifying.WineDatasetAsset import WineDatasetAsset

__all__ = [
    "ClassificationDatasetAsset",
    "ToyClassificationDatasetAsset",
    "IrisDatasetAsset",
    "PenguinsDatasetAsset",
    "WineDatasetAsset",
    "BreastCancerDatasetAsset",
]
