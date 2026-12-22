from __future__ import annotations

import numpy as np
import pytest

from fgx.datasetting import DatasetPipeline
from fgx.datasetting.classifying import SyntheticClassificationDatasetAsset
from fgx.datasetting.synthetic_scenarios import SCENARIOS

# --- sweet path ---


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_synthetic_classification_labels_follow_sign_of_g(scenario: str) -> None:
    asset = SyntheticClassificationDatasetAsset(scenario, rng=0)
    features = asset.feature_dataframe()
    g = np.sin(features["x1"].to_numpy()) + features["x2"].to_numpy()

    assert asset.problem_type() == "classification"
    np.testing.assert_array_equal(asset.target_series().to_numpy(), (g > 0).astype(int))
    assert asset.class_names() == ["negative", "positive"]


def test_synthetic_classification_model_builder_returns_sigmoid_probabilities() -> None:
    asset = SyntheticClassificationDatasetAsset("non_uniform_x2", 100, rng=3)

    pipeline = DatasetPipeline(asset, asset.model_builder()).fit()
    probabilities = pipeline.predict_callable()(asset.feature_dataframe())
    features = asset.feature_dataframe()
    g = np.sin(features["x1"].to_numpy()) + features["x2"].to_numpy()

    np.testing.assert_allclose(probabilities[:, 1], 1.0 / (1.0 + np.exp(-g)))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert pipeline.base_configuration().classes() == ["negative", "positive"]


def test_synthetic_classification_scenario_and_name() -> None:
    asset = SyntheticClassificationDatasetAsset("correlation", 10, rng=0)

    assert asset.scenario() == "correlation"
    assert asset.name() == "synthetic_classification_correlation"
    assert asset.metadata().task == "classification"


def test_synthetic_classification_closed_form_scores_perfect_accuracy() -> None:
    asset = SyntheticClassificationDatasetAsset("uniform", 200, rng=5)

    pipeline = DatasetPipeline(asset, asset.model_builder(), test_size=0.5, rng=0).fit()

    assert pipeline.test_score() == pytest.approx(1.0)


# --- edge cases ---


def test_synthetic_classification_single_point() -> None:
    asset = SyntheticClassificationDatasetAsset("non_uniform_x1", 1, rng=0)

    assert asset.target_series().shape == (1,)


# --- error cases ---


def test_synthetic_classification_rejects_unknown_scenario() -> None:
    with pytest.raises(ValueError, match="scenario"):
        SyntheticClassificationDatasetAsset("spiral")


def test_synthetic_classification_rejects_invalid_half_width() -> None:
    with pytest.raises(ValueError, match="half_width"):
        SyntheticClassificationDatasetAsset("correlation", half_width=0.0)
