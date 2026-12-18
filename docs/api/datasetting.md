# fgx.datasetting

Datasets, model builders and the pipeline that connects them to
[`fgx.coring`](coring.md).

```python
from fgx.datasetting import (
    BikeSharingDatasetAsset,
    DatasetPipeline,
    PenguinsDatasetAsset,
    SklearnModelBuilder,
    dataset_names,
    load_dataset,
)
```

## Pipeline

::: fgx.datasetting.DatasetPipeline.DatasetPipeline

## Model builders

::: fgx.datasetting.modeling.ModelBuilder.ModelBuilder

::: fgx.datasetting.modeling.SklearnModelBuilder.SklearnModelBuilder

::: fgx.datasetting.modeling.ClosedFormModelBuilder.ClosedFormModelBuilder

::: fgx.datasetting.modeling.model_presets
    options:
      members:
        - MODEL_PRESETS
        - default_hyperparameters

## Catalog

::: fgx.datasetting.dataset_catalog.dataset_names

::: fgx.datasetting.dataset_catalog.dataset_metadata

::: fgx.datasetting.dataset_catalog.load_dataset

## Dataset assets

::: fgx.datasetting.DatasetAsset.DatasetAsset

::: fgx.datasetting.DatasetMetadata.DatasetMetadata

### Regression

::: fgx.datasetting.regressing.RegressionDatasetAsset.RegressionDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.regressing.BikeSharingDatasetAsset.BikeSharingDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.regressing.SyntheticRegressionDatasetAsset.SyntheticRegressionDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.regressing.ToyRegressionDatasetAsset.ToyRegressionDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.regressing.DiabetesDatasetAsset.DiabetesDatasetAsset
    options:
      heading_level: 4

### Classification

::: fgx.datasetting.classifying.ClassificationDatasetAsset.ClassificationDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.classifying.PenguinsDatasetAsset.PenguinsDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.classifying.SyntheticClassificationDatasetAsset.SyntheticClassificationDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.classifying.ToyClassificationDatasetAsset.ToyClassificationDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.classifying.IrisDatasetAsset.IrisDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.classifying.WineDatasetAsset.WineDatasetAsset
    options:
      heading_level: 4

::: fgx.datasetting.classifying.BreastCancerDatasetAsset.BreastCancerDatasetAsset
    options:
      heading_level: 4

### Synthetic scenarios

::: fgx.datasetting.synthetic_scenarios
    options:
      show_root_heading: true
