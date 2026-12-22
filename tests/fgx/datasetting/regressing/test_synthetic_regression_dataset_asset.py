from __future__ import annotations

import numpy as np
import pytest

from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import DatasetPipeline
from fgx.datasetting.modeling import ClosedFormModelBuilder
from fgx.datasetting.regressing import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import SCENARIOS, sample_scenario

# --- sweet path ---


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_synthetic_regression_target_is_paper_toy_model(scenario: str) -> None:
    asset = SyntheticRegressionDatasetAsset(scenario, rng=0)
    features = asset.feature_dataframe()

    assert asset.problem_type() == "regression"
    assert features.shape == (500, 2)
    np.testing.assert_allclose(
        asset.target_series().to_numpy(), np.sin(features["x1"]) + features["x2"]
    )


def test_synthetic_regression_features_match_sample_scenario() -> None:
    asset = SyntheticRegressionDatasetAsset("non_uniform_x1", 80, sigma=np.pi / 2, rng=4)

    expected = sample_scenario("non_uniform_x1", 80, sigma=np.pi / 2, rng=4)
    np.testing.assert_array_equal(asset.feature_dataframe().to_numpy(), expected.to_numpy())
    assert asset.scenario() == "non_uniform_x1"
    assert asset.name() == "synthetic_regression_non_uniform_x1"


def test_synthetic_regression_model_builder_explains_the_closed_form_model() -> None:
    asset = SyntheticRegressionDatasetAsset("correlation", 60, rng=1)
    builder = asset.model_builder()

    pipeline = DatasetPipeline(asset, builder).fit()

    assert isinstance(builder, ClosedFormModelBuilder)
    np.testing.assert_allclose(
        pipeline.predict_callable()(asset.feature_dataframe()), asset.target_series()
    )
    assert isinstance(pipeline.base_configuration(), RegressionBaseConfiguration)


def test_synthetic_regression_metadata() -> None:
    metadata = SyntheticRegressionDatasetAsset(n=5, rng=0).metadata()

    assert metadata.target == "y"
    assert metadata.license == "MIT"
    assert "Distribution-Aware" in metadata.citation


# --- edge cases ---


def test_synthetic_regression_single_point() -> None:
    asset = SyntheticRegressionDatasetAsset("uniform", 1, rng=0)

    assert asset.feature_dataframe().shape == (1, 2)


# --- error cases ---


def test_synthetic_regression_rejects_unknown_scenario() -> None:
    with pytest.raises(ValueError, match="scenario"):
        SyntheticRegressionDatasetAsset("spiral")


def test_synthetic_regression_rejects_non_positive_sigma() -> None:
    with pytest.raises(ValueError, match="sigma"):
        SyntheticRegressionDatasetAsset("non_uniform_x2", sigma=-1.0)
