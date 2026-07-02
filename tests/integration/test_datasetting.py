from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import DatasetPipeline
from fgx.datasetting.modeling import SklearnModelBuilder
from fgx.datasetting.regressing import ToyRegressionDatasetAsset


def test_datasetting_pipeline_to_configuration_context_workflow() -> None:
    dataset_asset = ToyRegressionDatasetAsset(n=20, noise=0.1, seed=42)
    pipeline = DatasetPipeline(dataset_asset, SklearnModelBuilder(LinearRegression())).fit()

    base_configuration = pipeline.base_configuration()
    first_feature = dataset_asset.columns()[0]
    feature_values = dataset_asset.feature_dataframe()[first_feature].to_numpy(dtype=float)

    configuration_context = ConfigurationContext(
        base_configuration=base_configuration,
        feature_configurations=[
            NumericalFeatureConfiguration(
                first_feature, np.asarray(feature_values[:2], dtype=float)
            ),
        ],
    )
    explanation = ExplanationContext(configuration_context).generate("uniform")

    assert explanation.predictions.shape() == explanation.localities.shape()
