"""Dataset assets, model builders and the dataset-to-model pipeline.

- Dataset assets (:class:`DatasetAsset` and its subclasses) expose a pandas
  feature frame, a target and :class:`DatasetMetadata` with credits.
  The paper's datasets are :class:`BikeSharingDatasetAsset`,
  :class:`PenguinsDatasetAsset` and the synthetic
  :class:`SyntheticRegressionDatasetAsset` /
  :class:`SyntheticClassificationDatasetAsset` (see
  :mod:`fgx.datasetting.synthetic_scenarios` for the closed-form toy models).
- Model builders (:class:`SklearnModelBuilder`, with named presets, and
  :class:`ClosedFormModelBuilder`) turn data into a prediction callable.
- :class:`DatasetPipeline` splits, cleans, fits, scores and exports a
  base configuration for :mod:`fgx.coring`.
- :mod:`fgx.datasetting.dataset_catalog` finds the bundled datasets by name.
"""

from fgx.datasetting.classifying import (
    BreastCancerDatasetAsset,
    ClassificationDatasetAsset,
    IrisDatasetAsset,
    PenguinsDatasetAsset,
    SyntheticClassificationDatasetAsset,
    ToyClassificationDatasetAsset,
    WineDatasetAsset,
)
from fgx.datasetting.dataset_catalog import (
    dataset_metadata,
    dataset_names,
    load_dataset,
)
from fgx.datasetting.DatasetAsset import DatasetAsset
from fgx.datasetting.DatasetMetadata import DatasetMetadata
from fgx.datasetting.DatasetPipeline import DatasetPipeline
from fgx.datasetting.modeling import (
    MODEL_PRESETS,
    ClosedFormModelBuilder,
    ModelBuilder,
    SklearnModelBuilder,
)
from fgx.datasetting.regressing import (
    BikeSharingDatasetAsset,
    DiabetesDatasetAsset,
    RegressionDatasetAsset,
    SyntheticRegressionDatasetAsset,
    ToyRegressionDatasetAsset,
)

__all__ = [
    "DatasetAsset",
    "DatasetMetadata",
    "DatasetPipeline",
    "ModelBuilder",
    "SklearnModelBuilder",
    "ClosedFormModelBuilder",
    "MODEL_PRESETS",
    "ClassificationDatasetAsset",
    "ToyClassificationDatasetAsset",
    "SyntheticClassificationDatasetAsset",
    "IrisDatasetAsset",
    "WineDatasetAsset",
    "BreastCancerDatasetAsset",
    "PenguinsDatasetAsset",
    "RegressionDatasetAsset",
    "ToyRegressionDatasetAsset",
    "SyntheticRegressionDatasetAsset",
    "DiabetesDatasetAsset",
    "BikeSharingDatasetAsset",
    "dataset_names",
    "dataset_metadata",
    "load_dataset",
]
