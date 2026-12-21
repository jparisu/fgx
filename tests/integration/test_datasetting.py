from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

import fgx
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import (
    BikeSharingDatasetAsset,
    DatasetPipeline,
    PenguinsDatasetAsset,
    SklearnModelBuilder,
    SyntheticClassificationDatasetAsset,
)
from fgx.datasetting.regressing import ToyRegressionDatasetAsset


def test_datasetting_pipeline_to_explanation_configuration_workflow() -> None:
    dataset_asset = ToyRegressionDatasetAsset(n=20, noise=0.1, rng=42)
    pipeline = DatasetPipeline(dataset_asset, SklearnModelBuilder(LinearRegression())).fit()

    base_configuration = pipeline.base_configuration()
    first_feature = dataset_asset.columns()[0]
    feature_values = dataset_asset.feature_dataframe()[first_feature].to_numpy(dtype=float)

    configuration_context = ExplanationConfiguration(
        base_configuration=base_configuration,
        feature_configurations=[
            NumericalFeatureConfiguration(
                first_feature, np.asarray(feature_values[:2], dtype=float)
            ),
        ],
    )
    explanation = ExplanationContext(configuration_context).generate("uniform")

    assert explanation.predictions.shape() == explanation.weights.shape()


def test_penguins_with_text_island_fit_random_forest_and_predict_proba() -> None:
    builder = SklearnModelBuilder.from_preset("random_forest", "classification", rng=0)
    pipeline = DatasetPipeline(PenguinsDatasetAsset(), builder, test_size=0.5, rng=0).fit()

    test_features = pipeline.test_features()
    probabilities = pipeline.fitted_model().predict_proba(test_features)  # type: ignore[attr-defined]
    configuration = pipeline.base_configuration()
    by_class = configuration.predict(configuration.dataset)

    assert test_features["island"].map(type).eq(str).all()
    assert probabilities.shape == (171, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert list(by_class) == ["Adelie", "Chinstrap", "Gentoo"]
    np.testing.assert_allclose(by_class["Gentoo"], probabilities[:, 2])
    score = pipeline.test_score()
    assert score is not None and score > 0.9

    # The explained model receives the raw columns of the virtual (ICE) rows.
    grid = np.linspace(35.0, 55.0, 5)
    context = ExplanationConfiguration(
        base_configuration=configuration,
        feature_configurations=[NumericalFeatureConfiguration("bill_length_mm", grid)],
    )
    assert context.get_grid_predictions().shape() == (5, 171)


def test_bike_sharing_fits_with_library_defaults() -> None:
    builder = SklearnModelBuilder.from_preset(
        "random_forest", "regression", rng=2, n_estimators=50, max_depth=10
    )
    pipeline = DatasetPipeline(BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=2).fit()
    configuration = pipeline.base_configuration()

    assert len(configuration.dataset) == 243
    assert "casual" not in configuration.dataset.columns
    score = pipeline.test_score()
    assert score is not None and score > 0.7
    predictions = configuration.predict(configuration.dataset)["target"]
    assert predictions.shape == (243,)

    context = ExplanationConfiguration(
        base_configuration=configuration,
        feature_configurations=[NumericalFeatureConfiguration("temp", np.linspace(0, 30, 4))],
    )
    assert context.get_grid_predictions().shape() == (4, 243)


def test_synthetic_classification_closed_form_pipeline() -> None:
    asset = SyntheticClassificationDatasetAsset("correlation", 100, rng=0)

    configuration = DatasetPipeline(asset, asset.model_builder()).fit().base_configuration()
    probabilities = configuration.predict(configuration.dataset)

    np.testing.assert_allclose(probabilities["negative"] + probabilities["positive"], 1.0)


_INSTALLED_CHECK = """
import os
import sys

site_dir = os.path.realpath(sys.argv[1])
blocked = os.path.realpath(sys.argv[2])
sys.path[:] = [site_dir] + [
    entry for entry in sys.path
    if entry and not os.path.realpath(entry).startswith(blocked)
]

import fgx
from importlib.resources import files

from fgx.datasetting import BikeSharingDatasetAsset, PenguinsDatasetAsset

assert os.path.realpath(fgx.__file__).startswith(site_dir), fgx.__file__
assert str(files("fgx.datasetting")).startswith(site_dir)
print(BikeSharingDatasetAsset().feature_dataframe().shape)
print(PenguinsDatasetAsset().feature_dataframe().shape)
"""


def test_bundled_datasets_load_from_an_installed_copy_of_the_package(tmp_path: Path) -> None:
    source_package = Path(fgx.__file__).resolve().parent
    site_dir = tmp_path / "site-packages"
    shutil.copytree(source_package, site_dir / "fgx", ignore=shutil.ignore_patterns("__pycache__"))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            _INSTALLED_CHECK,
            str(site_dir),
            str(source_package.parent),
        ],
        cwd=elsewhere,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split("\n")[:2] == ["(728, 12)", "(342, 5)"]
