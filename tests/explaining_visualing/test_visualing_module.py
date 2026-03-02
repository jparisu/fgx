from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing.ClassificationBaseConfiguration import ClassificationBaseConfiguration
from fgx.coring.configuring.basing.RegressionBaseConfiguration import RegressionBaseConfiguration
from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.configuring.featuring.CategoricalFeatureConfiguration import CategoricalFeatureConfiguration
from fgx.coring.configuring.featuring.ContinuousFeatureConfiguration import ContinuousFeatureConfiguration
from fgx.coring.ExplainerContext import ExplainerContext
from fgx.explaining.visualing import (
    averaging_predictions,
    distribution,
    histogram,
    individual_predictions,
    real_predictions,
)
from fgx.explaining.visualing.classifying import categorical as classification_categorical
from fgx.explaining.visualing.classifying import numeric as classification_numeric
from fgx.explaining.visualing.regressing import categorical as regression_categorical
from fgx.explaining.visualing.regressing import numeric as regression_numeric
from fgx.resourcing.modeling.DummyClassificationModel import DummyClassificationModel
from fgx.resourcing.modeling.DummyRegressionModel import DummyRegressionModel
from fgx.visualizing.dataplotting.d2.derivating import WeightedOpacityLine_DP2
from fgx.visualizing.dataplotting.d2.primitiving import Histogram_DP2, Line_DP2, Scatter_DP2
from fgx.visualizing.dataplotting.primitiving import DP_Collection


def _build_regression_numeric_context() -> ExplainerContext:
    df_x = pd.DataFrame({"x": np.array([0.0, 1.0, 2.0, 3.0]), "z": np.array([1.0, 2.0, 3.0, 4.0])})
    model = DummyRegressionModel(lambda x: 2.0 * x["x"].to_numpy(dtype=float) + 0.5 * x["z"].to_numpy(dtype=float))
    base = RegressionBaseConfiguration(model=model, df_X=df_x)
    feature = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.linspace(0.0, 3.0, 6))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplainerContext(configuration=configuration)


def _build_regression_categorical_context() -> ExplainerContext:
    df_x = pd.DataFrame({"cat": np.array(["a", "b", "c", "a"]), "z": np.array([1.0, 2.0, 3.0, 4.0])})

    def _predict(frame: pd.DataFrame) -> np.ndarray:
        mapped = frame["cat"].map({"a": 0.1, "b": 0.5, "c": 0.9}).to_numpy(dtype=float)
        return mapped + 0.1 * frame["z"].to_numpy(dtype=float)

    model = DummyRegressionModel(_predict)
    base = RegressionBaseConfiguration(model=model, df_X=df_x)
    feature = CategoricalFeatureConfiguration(study_feature="cat", feature_values=np.array(["a", "b", "c"]))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplainerContext(configuration=configuration)


def _build_classification_numeric_context() -> ExplainerContext:
    df_x = pd.DataFrame({"x": np.array([0.0, 1.0, 2.0, 3.0]), "z": np.ones(4)})

    def _predict_proba(frame: pd.DataFrame) -> np.ndarray:
        pos = np.clip(0.1 + 0.2 * frame["x"].to_numpy(dtype=float), 0.0, 1.0)
        return np.column_stack((1.0 - pos, pos))

    model = DummyClassificationModel(model_prediction_proba=_predict_proba, classes=["neg", "pos"])
    base = ClassificationBaseConfiguration(model=model, df_X=df_x)
    feature = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.linspace(0.0, 3.0, 7))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplainerContext(configuration=configuration)


def _build_classification_categorical_context() -> ExplainerContext:
    df_x = pd.DataFrame({"cat": np.array(["a", "b", "c", "a", "b"]), "z": np.ones(5)})

    def _predict_proba(frame: pd.DataFrame) -> np.ndarray:
        pos = frame["cat"].map({"a": 0.2, "b": 0.55, "c": 0.85}).to_numpy(dtype=float)
        return np.column_stack((1.0 - pos, pos))

    model = DummyClassificationModel(model_prediction_proba=_predict_proba, classes=["neg", "pos"])
    base = ClassificationBaseConfiguration(model=model, df_X=df_x)
    feature = CategoricalFeatureConfiguration(study_feature="cat", feature_values=np.array(["a", "b", "c"]))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplainerContext(configuration=configuration)


def test_explainer_context_exposes_marginal_bins_for_histogram_defaults() -> None:
    context = _build_regression_numeric_context()
    marginal_bins = context.marginal_bin_count("x")

    assert marginal_bins is not None
    assert marginal_bins > 0
    assert context.marginal_division("x") is not None


def test_regression_numeric_visual_functions_return_expected_plotters() -> None:
    context = _build_regression_numeric_context()

    histogram_plotter = regression_numeric.histogram(context=context, feature="x")
    real_predictions_plotter = regression_numeric.real_predictions(context=context, feature="x")
    distribution_plotter = regression_numeric.distribution(context=context, feature="x")
    individual_plotter = regression_numeric.individual_predictions(
        context=context,
        feature="x",
        locality_technique="kernel",
    )
    average_plotter = regression_numeric.averaging_predictions(
        context=context,
        feature="x",
        locality_technique="kernel",
    )

    assert isinstance(histogram_plotter, Histogram_DP2)
    assert histogram_plotter.params.bins == context.marginal_bin_count("x")

    assert isinstance(real_predictions_plotter, Scatter_DP2)
    assert isinstance(distribution_plotter, Scatter_DP2)
    np.testing.assert_allclose(distribution_plotter.y, np.zeros_like(distribution_plotter.y))

    assert isinstance(individual_plotter, DP_Collection)
    assert len(individual_plotter.plotters) == len(context.get_configuration().base.df_X)
    assert isinstance(individual_plotter.plotters[0], WeightedOpacityLine_DP2)

    assert isinstance(average_plotter, Line_DP2)


def test_regression_categorical_visual_functions_return_expected_plotters() -> None:
    context = _build_regression_categorical_context()

    histogram_plotter = regression_categorical.histogram(context=context, feature="cat")
    real_predictions_plotter = regression_categorical.real_predictions(context=context, feature="cat")
    distribution_plotter = regression_categorical.distribution(context=context, feature="cat")
    individual_plotter = regression_categorical.individual_predictions(context=context, feature="cat")
    average_plotter = regression_categorical.averaging_predictions(context=context, feature="cat")

    assert isinstance(histogram_plotter, Histogram_DP2)
    assert isinstance(real_predictions_plotter, Scatter_DP2)
    assert isinstance(distribution_plotter, Scatter_DP2)

    assert isinstance(individual_plotter, DP_Collection)
    assert isinstance(individual_plotter.plotters[0], Line_DP2)

    assert isinstance(average_plotter, Scatter_DP2)


def test_classification_numeric_visual_functions_support_output_selection() -> None:
    context = _build_classification_numeric_context()

    real_predictions_plotter = classification_numeric.real_predictions(context=context, feature="x", output="pos")
    average_plotter = classification_numeric.averaging_predictions(
        context=context,
        feature="x",
        output="pos",
        locality_technique="marginal",
    )

    assert isinstance(real_predictions_plotter, Scatter_DP2)
    assert np.all(real_predictions_plotter.y >= 0.0)
    assert np.all(real_predictions_plotter.y <= 1.0)

    assert isinstance(average_plotter, Line_DP2)
    assert np.all(average_plotter.y >= 0.0)
    assert np.all(average_plotter.y <= 1.0)


def test_factory_functions_dispatch_by_context_kind_and_feature_type() -> None:
    regression_numeric_context = _build_regression_numeric_context()
    classification_categorical_context = _build_classification_categorical_context()

    histogram_plotter = histogram(regression_numeric_context, feature="x")
    real_predictions_plotter = real_predictions(classification_categorical_context, feature="cat", output="pos")
    distribution_plotter = distribution(classification_categorical_context, feature="cat")
    individual_plotter = individual_predictions(classification_categorical_context, feature="cat", output="pos")
    average_plotter = averaging_predictions(classification_categorical_context, feature="cat", output="pos")

    assert isinstance(histogram_plotter, Histogram_DP2)
    assert isinstance(real_predictions_plotter, Scatter_DP2)
    assert isinstance(distribution_plotter, Scatter_DP2)
    assert isinstance(individual_plotter, DP_Collection)
    assert isinstance(average_plotter, Scatter_DP2)


def test_classification_categorical_module_exposes_expected_shapes() -> None:
    context = _build_classification_categorical_context()

    individual_plotter = classification_categorical.individual_predictions(
        context=context,
        feature="cat",
        output="pos",
        locality_technique="kernel",
    )

    assert isinstance(individual_plotter, DP_Collection)
    assert len(individual_plotter.plotters) == len(context.get_configuration().base.df_X)
