from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing.ClassificationBaseConfiguration import ClassificationBaseConfiguration
from fgx.coring.configuring.basing.RegressionBaseConfiguration import RegressionBaseConfiguration
from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.configuring.featuring.CategoricalFeatureConfiguration import CategoricalFeatureConfiguration
from fgx.coring.configuring.featuring.ContinuousFeatureConfiguration import ContinuousFeatureConfiguration
from fgx.coring.ExplanationContext import ExplanationContext
from fgx.explaining import (
    ClassificationCategoricalExplainer,
    ClassificationNumericExplainer,
    RegressionCategoricalExplainer,
    RegressionNumericExplainer,
    build_ale,
    build_ice,
    build_pdp,
    create_feature_explainer,
)
from fgx.mathing.distributing.sampling.DeltaWeightedSamplingDistribution import DeltaWeightedSamplingDistribution
from fgx.mathing.distributing.sampling.KernelWeightedSamplingDistribution import KernelWeightedSamplingDistribution
from fgx.mathing.distributing.sampling.MarginalWeightedSamplingDistribution import MarginalWeightedSamplingDistribution
from fgx.resourcing.modeling.DummyClassificationModel import DummyClassificationModel
from fgx.resourcing.modeling.DummyRegressionModel import DummyRegressionModel
from fgx.visualizing.dataplotting.d2.primitiving import Line_DP2, LineSet_DP2, Scatter_DP2


def _build_regression_numeric_context() -> ExplanationContext:
    df_x = pd.DataFrame(
        {
            "x": np.array([0.0, 1.0, 2.0, 3.0]),
            "z": np.array([10.0, 20.0, 30.0, 40.0]),
        }
    )
    model = DummyRegressionModel(lambda x: 1.5 * x["x"].to_numpy(dtype=float) + 0.1 * x["z"].to_numpy(dtype=float))
    base = RegressionBaseConfiguration(model=model, df_X=df_x)
    feature = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.linspace(0.0, 3.0, 5))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplanationContext(configuration=configuration)


def _build_regression_categorical_context() -> ExplanationContext:
    df_x = pd.DataFrame(
        {
            "cat": np.array(["a", "b", "c", "a"]),
            "z": np.array([10.0, 20.0, 30.0, 40.0]),
        }
    )

    def _prediction(frame: pd.DataFrame) -> np.ndarray:
        mapped = frame["cat"].map({"a": 0.1, "b": 0.5, "c": 0.9}).to_numpy(dtype=float)
        return mapped + 0.01 * frame["z"].to_numpy(dtype=float)

    model = DummyRegressionModel(_prediction)
    base = RegressionBaseConfiguration(model=model, df_X=df_x)
    feature = CategoricalFeatureConfiguration(study_feature="cat", feature_values=np.array(["a", "b", "c"]))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplanationContext(configuration=configuration)


def _build_classification_numeric_context() -> ExplanationContext:
    df_x = pd.DataFrame(
        {
            "x": np.array([0.0, 1.0, 2.0, 3.0]),
            "z": np.array([1.0, 1.0, 1.0, 1.0]),
        }
    )

    def _prediction_proba(frame: pd.DataFrame) -> np.ndarray:
        score = np.clip(0.2 + 0.15 * frame["x"].to_numpy(dtype=float), 0.0, 1.0)
        return np.column_stack((1.0 - score, score))

    model = DummyClassificationModel(model_prediction_proba=_prediction_proba, classes=["neg", "pos"])
    base = ClassificationBaseConfiguration(model=model, df_X=df_x)
    feature = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.linspace(0.0, 3.0, 6))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplanationContext(configuration=configuration)


def _build_classification_categorical_context() -> ExplanationContext:
    df_x = pd.DataFrame(
        {
            "cat": np.array(["a", "b", "c", "a", "b"]),
            "z": np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        }
    )

    def _prediction_proba(frame: pd.DataFrame) -> np.ndarray:
        score = frame["cat"].map({"a": 0.2, "b": 0.55, "c": 0.85}).to_numpy(dtype=float)
        return np.column_stack((1.0 - score, score))

    model = DummyClassificationModel(model_prediction_proba=_prediction_proba, classes=["neg", "pos"])
    base = ClassificationBaseConfiguration(model=model, df_X=df_x)
    feature = CategoricalFeatureConfiguration(study_feature="cat", feature_values=np.array(["a", "b", "c"]))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplanationContext(configuration=configuration)


def test_factory_creates_specialized_explainers() -> None:
    regression_numeric = create_feature_explainer(_build_regression_numeric_context(), "x")
    regression_categorical = create_feature_explainer(_build_regression_categorical_context(), "cat")
    classification_numeric = create_feature_explainer(_build_classification_numeric_context(), "x")
    classification_categorical = create_feature_explainer(_build_classification_categorical_context(), "cat")

    assert isinstance(regression_numeric, RegressionNumericExplainer)
    assert isinstance(regression_categorical, RegressionCategoricalExplainer)
    assert isinstance(classification_numeric, ClassificationNumericExplainer)
    assert isinstance(classification_categorical, ClassificationCategoricalExplainer)


def test_regression_numeric_explanations_return_plotters_and_distributions() -> None:
    explainer = RegressionNumericExplainer(_build_regression_numeric_context(), "x")

    pdp = explainer.pdp(locality_technique="uniform")
    ice = explainer.ice(locality_technique="kernel")
    ale = explainer.ale(locality_technique="marginal")

    assert isinstance(pdp.plotter, Line_DP2)
    assert isinstance(pdp.distribution, DeltaWeightedSamplingDistribution)
    assert pdp.values.ndim == 1

    assert isinstance(ice.plotter, LineSet_DP2)
    assert isinstance(ice.distribution, KernelWeightedSamplingDistribution)
    assert ice.values.ndim == 2

    assert isinstance(ale.plotter, Line_DP2)
    assert isinstance(ale.distribution, MarginalWeightedSamplingDistribution)
    assert ale.values.ndim == 1


def test_regression_categorical_explanations_include_category_labels() -> None:
    explainer = RegressionCategoricalExplainer(_build_regression_categorical_context(), "cat")

    ice = explainer.ice(locality_technique="uniform")
    ale = explainer.ale(locality_technique="kernel")

    assert isinstance(ice.plotter, LineSet_DP2)
    assert isinstance(ice.distribution, DeltaWeightedSamplingDistribution)
    assert ice.category_labels is not None
    assert ice.category_labels.tolist() == ["a", "b", "c"]

    assert isinstance(ale.plotter, Scatter_DP2)
    assert isinstance(ale.distribution, KernelWeightedSamplingDistribution)


def test_classification_numeric_defaults_to_first_output() -> None:
    default_explainer = ClassificationNumericExplainer(_build_classification_numeric_context(), "x")
    default_pdp = default_explainer.pdp(locality_technique="uniform")
    assert default_pdp.output_name == "neg"

    pos_explainer = ClassificationNumericExplainer(_build_classification_numeric_context(), "x", output="pos")
    pos_ice = pos_explainer.ice(locality_technique="marginal")
    assert pos_ice.output_name == "pos"
    assert isinstance(pos_ice.distribution, MarginalWeightedSamplingDistribution)


def test_classification_categorical_and_generic_functions() -> None:
    context = _build_classification_categorical_context()

    pdp = build_pdp(context, feature="cat", output="pos", locality_technique="uniform")
    ice = build_ice(context, feature="cat", output="pos", locality_technique="marginal")
    ale = build_ale(context, feature="cat", output="pos", locality_technique="kernel")

    assert isinstance(pdp.plotter, Scatter_DP2)
    assert isinstance(pdp.distribution, DeltaWeightedSamplingDistribution)

    assert isinstance(ice.plotter, LineSet_DP2)
    assert isinstance(ice.distribution, MarginalWeightedSamplingDistribution)

    assert isinstance(ale.plotter, Scatter_DP2)
    assert isinstance(ale.distribution, KernelWeightedSamplingDistribution)
