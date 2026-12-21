from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import ClassificationBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.distributing import Distribution


def test_full_coring_workflow_with_marginal_locality() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 5.0]})
    configuration_context = ExplanationConfiguration(
        base_configuration=ClassificationBaseConfiguration(
            model=lambda X: np.column_stack(
                (
                    X["x"].to_numpy(dtype=float),
                    X["x"].to_numpy(dtype=float) + X["y"].to_numpy(dtype=float),
                )
            ),
            dataset=dataset,
        ),
        feature_configurations=[
            NumericalFeatureConfiguration("x", np.array([0.0, 1.0])),
        ],
    )
    explanation_context = ExplanationContext(configuration_context)

    explanation = explanation_context.generate("marginal")
    point_explanation = explanation.for_point(0)
    class_explanation = explanation.for_class("class_1")
    distributions = class_explanation.distributions("weighted_histogram")

    assert explanation.predictions.shape() == (2, 3)
    assert explanation.weights.shape() == (2, 3)
    assert point_explanation.predictions.shape() == (2,)
    assert class_explanation.predictions[1, 2] == 6.0
    assert distributions.shape() == (2,)
    assert isinstance(distributions[0], Distribution)


def _penguin_like_dataset() -> pd.DataFrame:
    from fgx.mathing.randoming import RandomGenerator

    rng = RandomGenerator(21).numpy
    n = 150
    island = rng.choice(np.array(["Biscoe", "Dream", "Torgersen"]), size=n)
    bill = rng.normal(44.0, 5.0, n) + (island == "Dream") * 4.0
    return pd.DataFrame({"island": island, "bill": bill, "station": "Palmer"})


def _penguin_pipeline(dataset: pd.DataFrame):  # type: ignore[no-untyped-def]
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    species = np.where(
        dataset["island"] == "Biscoe",
        "Gentoo",
        np.where(dataset["bill"] > 46.0, "Chinstrap", "Adelie"),
    )
    encoder = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), ["island", "station"])],
        remainder="passthrough",
    )
    return make_pipeline(encoder, RandomForestClassifier(n_estimators=15, random_state=0)).fit(
        dataset, species
    )


def test_string_feature_is_explained_through_a_one_hot_pipeline() -> None:
    from fgx.coring.configuring.featuring import CategoricalFeatureConfiguration
    from fgx.coring.configuring.localiting import default_localities
    from fgx.explaining.summarizing import ExplanationSummary1D

    dataset = _penguin_like_dataset()
    pipeline = _penguin_pipeline(dataset)
    base = ClassificationBaseConfiguration(pipeline.predict_proba, dataset)
    configuration = CategoricalFeatureConfiguration.from_default(dataset, "island")
    localities = default_localities(dataset, [configuration], smoothing=0.0)

    explanation = ExplanationContext(
        ExplanationConfiguration(base, [configuration], localities)
    ).generate("kernel")

    assert base.classes() == ["Adelie", "Chinstrap", "Gentoo"]
    curves = [
        ExplanationSummary1D(explanation, class_selector=name).pdp_curve().y
        for name in base.classes()
    ]
    np.testing.assert_allclose(np.sum(curves, axis=0), 1.0, atol=1e-12)
    biscoe = dataset[dataset["island"] == "Biscoe"]
    np.testing.assert_allclose(curves[2][0], pipeline.predict_proba(biscoe)[:, 2].mean())


def test_numerical_feature_with_string_complement_columns_through_a_pipeline() -> None:
    from fgx.explaining.summarizing import ExplanationSummary1D

    dataset = _penguin_like_dataset()
    pipeline = _penguin_pipeline(dataset)
    base = ClassificationBaseConfiguration(pipeline.predict_proba, dataset)
    configuration = NumericalFeatureConfiguration.from_default(dataset, "bill", n_points=25)

    context = ExplanationContext(ExplanationConfiguration(base, [configuration]))

    for locality in ("uniform", "marginal", "kernel"):
        summary = ExplanationSummary1D(context.generate(locality), class_selector="Gentoo")
        y = summary.pdp_curve().y
        assert y.shape == (25,)
        assert np.all((y[np.isfinite(y)] >= 0.0) & (y[np.isfinite(y)] <= 1.0))


def test_mixed_cyclic_and_categorical_study_features_work_end_to_end() -> None:
    from fgx.coring.configuring.basing import RegressionBaseConfiguration
    from fgx.coring.configuring.featuring import CategoricalFeatureConfiguration
    from fgx.coring.configuring.localiting import default_localities
    from fgx.mathing.localiting import ProductLocality
    from fgx.mathing.localiting.kerneling import CategoricalKernel, CyclicKernel
    from fgx.mathing.randoming import RandomGenerator

    rng = RandomGenerator(4).numpy
    dataset = pd.DataFrame(
        {
            "month": rng.integers(1, 13, 120).astype(float),
            "weather": rng.choice(np.array(["GOOD", "MISTY", "RAIN"]), 120),
            "temp": rng.normal(15.0, 5.0, 120),
        }
    )

    def model(frame: pd.DataFrame) -> np.ndarray:
        rain = (frame["weather"] == "RAIN").to_numpy(float)
        return np.cos(frame["month"].to_numpy(float)) + frame["temp"].to_numpy(float) - rain

    configurations = [
        NumericalFeatureConfiguration("month", np.arange(1.0, 13.0)),
        CategoricalFeatureConfiguration.from_default(dataset, "weather"),
    ]
    localities = default_localities(dataset, configurations, periods={"month": 12}, smoothing=0.2)
    context = ExplanationContext(
        ExplanationConfiguration(
            RegressionBaseConfiguration(model, dataset), configurations, localities
        )
    )

    explanation = context.generate("kernel")
    factor = explanation.normalization_factor()

    assert explanation.predictions.shape() == (12, 3, 120)
    assert factor.shape() == (12, 3)
    assert np.all(factor._values > 0.0)
    assert explanation.distributions("kde").shape() == (12, 3)
    marginal = np.asarray(context.generate("marginal").weights._values, dtype=float)
    assert set(np.unique(marginal).tolist()) <= {0.0, 1.0}
    assert np.all(marginal.sum(axis=1) <= 1.0)
    months = dataset["month"].to_numpy(int) - 1
    weathers = configurations[1].encode(dataset["weather"]).astype(int)
    own = marginal[months, weathers, np.arange(120)]
    np.testing.assert_array_equal(own, np.ones(120))
    kernel = context.configuration.locality("kernel").locality
    assert isinstance(kernel, ProductLocality)
    assert [type(factor) for factor in kernel.factors] == [CyclicKernel, CategoricalKernel]
    from fgx.explaining.summarizing import ExplanationSummary, ExplanationSummary1D

    summary = ExplanationSummary(explanation)
    assert summary.grid().keys() == ("month", "weather")
    assert summary.pdp().shape() == (12, 3)
    assert np.all(np.isfinite(summary.pdp()._values))
    np.testing.assert_allclose(summary.normalization_factor()._values, factor._values)
    with pytest.raises(ValueError, match="single study-feature"):
        ExplanationSummary1D(explanation)
