from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing.ClassificationBaseConfiguration import ClassificationBaseConfiguration
from fgx.coring.configuring.basing.RegressionBaseConfiguration import RegressionBaseConfiguration
from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.configuring.featuring.CategoricalFeatureConfiguration import CategoricalFeatureConfiguration
from fgx.coring.configuring.featuring.ContinuousFeatureConfiguration import ContinuousFeatureConfiguration
from fgx.coring.ExplanationContext import ExplanationContext
from fgx.explaining.visualing import (
    averaging_predictions,
    distribution,
    histogram,
    individual_predictions,
    prediction_distributions,
    prediction_distributions_3d,
    prediction_sigma_bands,
    real_predictions,
)
from fgx.explaining.visualing.classifying import categorical as classification_categorical
from fgx.explaining.visualing.classifying import numeric as classification_numeric
from fgx.explaining.visualing.regressing import categorical as regression_categorical
from fgx.explaining.visualing.regressing import numeric as regression_numeric
from fgx.resourcing.modeling.DummyClassificationModel import DummyClassificationModel
from fgx.resourcing.modeling.DummyRegressionModel import DummyRegressionModel
from fgx.visualizing.dataplotting.d2.derivating import (
    AccumulatedArea_DP2,
    AreaBetweenCurves_DP2,
    StdSigmaBands_DP2,
    VerticalLineWithDensity_DP2,
    WeightedColorWidthLine_DP2,
    WeightedOpacityAccumulatedArea_DP2,
    WeightedOpacityLine_DP2,
    WeightedStackHistogram_DP2,
    WeightedWidthLine_DP2,
)
from fgx.visualizing.dataplotting.d2.primitiving import Line_DP2, LineSet_DP2, Scatter_DP2
from fgx.visualizing.dataplotting.d3.derivating import ParallelCurveAreas_DP3
from fgx.visualizing.dataplotting.primitiving import DP_Collection


def _build_regression_numeric_context() -> ExplanationContext:
    df_x = pd.DataFrame({"x": np.array([0.0, 1.0, 2.0, 3.0]), "z": np.array([1.0, 2.0, 3.0, 4.0])})
    model = DummyRegressionModel(lambda x: 2.0 * x["x"].to_numpy(dtype=float) + 0.5 * x["z"].to_numpy(dtype=float))
    base = RegressionBaseConfiguration(model=model, df_X=df_x)
    feature = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.linspace(0.0, 3.0, 6))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplanationContext(configuration=configuration)


def _build_regression_categorical_context() -> ExplanationContext:
    df_x = pd.DataFrame({"cat": np.array(["a", "b", "c", "a"]), "z": np.array([1.0, 2.0, 3.0, 4.0])})

    def _predict(frame: pd.DataFrame) -> np.ndarray:
        mapped = frame["cat"].map({"a": 0.1, "b": 0.5, "c": 0.9}).to_numpy(dtype=float)
        return mapped + 0.1 * frame["z"].to_numpy(dtype=float)

    model = DummyRegressionModel(_predict)
    base = RegressionBaseConfiguration(model=model, df_X=df_x)
    feature = CategoricalFeatureConfiguration(study_feature="cat", feature_values=np.array(["a", "b", "c"]))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplanationContext(configuration=configuration)


def _build_classification_numeric_context() -> ExplanationContext:
    df_x = pd.DataFrame({"x": np.array([0.0, 1.0, 2.0, 3.0]), "z": np.ones(4)})

    def _predict_proba(frame: pd.DataFrame) -> np.ndarray:
        pos = np.clip(0.1 + 0.2 * frame["x"].to_numpy(dtype=float), 0.0, 1.0)
        return np.column_stack((1.0 - pos, pos))

    model = DummyClassificationModel(model_prediction_proba=_predict_proba, classes=["neg", "pos"])
    base = ClassificationBaseConfiguration(model=model, df_X=df_x)
    feature = ContinuousFeatureConfiguration(study_feature="x", feature_values=np.linspace(0.0, 3.0, 7))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplanationContext(configuration=configuration)


def _build_classification_categorical_context() -> ExplanationContext:
    df_x = pd.DataFrame({"cat": np.array(["a", "b", "c", "a", "b"]), "z": np.ones(5)})

    def _predict_proba(frame: pd.DataFrame) -> np.ndarray:
        pos = frame["cat"].map({"a": 0.2, "b": 0.55, "c": 0.85}).to_numpy(dtype=float)
        return np.column_stack((1.0 - pos, pos))

    model = DummyClassificationModel(model_prediction_proba=_predict_proba, classes=["neg", "pos"])
    base = ClassificationBaseConfiguration(model=model, df_X=df_x)
    feature = CategoricalFeatureConfiguration(study_feature="cat", feature_values=np.array(["a", "b", "c"]))
    configuration = CoreConfiguration(base=base, study_features=[feature])
    configuration.check(throw=True)
    return ExplanationContext(configuration=configuration)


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
    prediction_distributions_plotter = regression_numeric.prediction_distributions(
        context=context,
        feature="x",
        locality_technique="kernel",
    )
    average_marginal_lines = regression_numeric.averaging_predictions(
        context=context,
        feature="x",
        locality_technique="marginal",
        marginal_bins_as_lines=True,
    )

    assert isinstance(histogram_plotter, WeightedStackHistogram_DP2)
    assert histogram_plotter.params[0].bins == context.marginal_bin_count("x")
    assert np.isclose(float(np.max(histogram_plotter.counts[0])), 1.0)

    assert isinstance(real_predictions_plotter, Scatter_DP2)
    assert isinstance(distribution_plotter, Scatter_DP2)
    np.testing.assert_allclose(distribution_plotter.y, np.full_like(distribution_plotter.y, 0.1))

    assert isinstance(individual_plotter, DP_Collection)
    assert len(individual_plotter.plotters) == len(context.get_configuration().base.df_X)
    assert isinstance(individual_plotter.plotters[0], WeightedOpacityLine_DP2)

    assert isinstance(average_plotter, WeightedWidthLine_DP2)
    assert isinstance(prediction_distributions_plotter, DP_Collection)
    assert len(prediction_distributions_plotter.plotters) == len(context.study_feature_values("x", source="grid"))
    assert isinstance(prediction_distributions_plotter.plotters[0], VerticalLineWithDensity_DP2)
    assert isinstance(average_marginal_lines, LineSet_DP2)
    assert len(average_marginal_lines.segments) == context.marginal_bin_count("x")
    assert len(average_marginal_lines.segments) > 0

    stacked_weights = np.stack(context.locality_weights(locality_technique="kernel").targets, axis=0).astype(float)
    total_weights = np.sum(stacked_weights, axis=0)
    max_total = float(np.max(total_weights))
    expected_mass = total_weights / max_total if max_total > 0.0 else np.zeros_like(total_weights)
    areas = np.asarray(
        [
            float(np.trapezoid(plotter.density, plotter.y)) * float(plotter.width)
            for plotter in prediction_distributions_plotter.plotters
        ],
        dtype=float,
    )
    max_area = float(np.max(areas))
    area_mass = areas / max_area if max_area > 0.0 else np.zeros_like(areas)
    np.testing.assert_allclose(area_mass, expected_mass, atol=5e-2)


def test_regression_numeric_prediction_distributions_3d_returns_expected_plotter() -> None:
    context = _build_regression_numeric_context()
    plotter = regression_numeric.prediction_distributions_3d(
        context=context,
        feature="x",
        locality_technique="kernel",
        theme="warm",
        azimuth=40.0,
        elevation=30.0,
        show_average_prediction=True,
        show_real_predictions=True,
    )

    assert isinstance(plotter, ParallelCurveAreas_DP3)
    assert plotter.theme == "warm"
    assert np.isclose(plotter.azimuth, 40.0)
    assert np.isclose(plotter.elevation, 30.0)
    assert plotter.z_matrix.shape == (len(context.study_feature_values("x", source="grid")), plotter.y_axis.shape[0])
    assert plotter._plane_line_xy is not None
    assert plotter._plane_scatter_xy is not None
    assert np.all(plotter.z_matrix >= 0.0)
    assert float(np.max(plotter.z_matrix)) <= 1.0 + 1e-9

    # Per-curve area follows normalized accumulated locality mass.
    stacked_weights = np.stack(context.locality_weights(locality_technique="kernel").targets, axis=0).astype(float)
    total_weights = np.sum(stacked_weights, axis=0)
    max_total = float(np.max(total_weights))
    expected_mass = total_weights / max_total if max_total > 0.0 else np.zeros_like(total_weights)
    z_areas = np.asarray(
        [
            float(np.trapezoid(plotter.z_matrix[idx], plotter.y_axis))
            for idx in range(plotter.z_matrix.shape[0])
        ]
    )
    max_area = float(np.max(z_areas))
    area_mass = z_areas / max_area if max_area > 0.0 else np.zeros_like(z_areas)
    np.testing.assert_allclose(area_mass, expected_mass, atol=5e-2)


def test_regression_numeric_prediction_distributions_3d_uses_matplotlib_colormap_gradient() -> None:
    context = _build_regression_numeric_context()
    plotter = regression_numeric.prediction_distributions_3d(
        context=context,
        feature="x",
        locality_technique="kernel",
        theme="viridis",
    )

    areas, lines = plotter._build_curve_plotters()
    assert len(areas) == len(lines) == len(context.study_feature_values("x", source="grid"))
    line_colors = [line.params.color.to_matplotlib() for line in lines if line.params.color is not None]
    area_colors = [area.params.fillcolor.to_matplotlib() for area in areas if area.params.fillcolor is not None]
    assert len(line_colors) == len(lines)
    assert len(area_colors) == len(areas)
    assert len(set(line_colors)) > 1
    assert all(color.startswith("#") for color in line_colors)
    assert line_colors == area_colors


def test_sigma_band_plotters_compute_expected_curves() -> None:
    x = np.asarray([0.0, 1.0, 2.0], dtype=float)
    distributions = np.asarray(
        [
            [0.0, 1.0, 2.0],
            [2.0, 3.0, 4.0],
        ],
        dtype=float,
    )
    bands = StdSigmaBands_DP2(
        x=x,
        distributions=distributions,
        n_areas=2,
        sigma_step=0.5,
        opacity_start=0.5,
        opacity_decay=0.5,
        min_opacity=0.1,
        params={"color": "blue", "label": "sigma bands"},
    )

    np.testing.assert_allclose(bands.mean, np.asarray([1.0, 2.0, 3.0], dtype=float))
    np.testing.assert_allclose(bands.std, np.asarray([1.0, 1.0, 1.0], dtype=float))
    np.testing.assert_allclose(bands.band_lowers[0], np.asarray([0.5, 1.5, 2.5], dtype=float))
    np.testing.assert_allclose(bands.band_uppers[0], np.asarray([1.5, 2.5, 3.5], dtype=float))
    np.testing.assert_allclose(bands.band_lowers[1], np.asarray([0.0, 1.0, 2.0], dtype=float))
    np.testing.assert_allclose(bands.band_uppers[1], np.asarray([2.0, 3.0, 4.0], dtype=float))
    np.testing.assert_allclose(np.asarray(bands.band_opacities, dtype=float), np.asarray([0.5, 0.25], dtype=float))

    # Smoke checks both backends.
    bands.matplotlib_plot()
    plotly_axis = bands.plotly_plot()
    assert len(plotly_axis.fig.data) == 4  # 2 traces per area band
    # Area traces should not render a single boundary line (upper-only artifact).
    for trace in plotly_axis.fig.data:
        if hasattr(trace, "line") and trace.line is not None and "width" in trace.line:
            assert float(trace.line["width"]) == 0.0

    bands_with_lines = StdSigmaBands_DP2(
        x=x,
        distributions=distributions,
        n_areas=2,
        sigma_step=0.5,
        plot_boundary_lines=True,
        params={"color": "blue", "label": "sigma bands"},
    )
    plotly_axis_with_lines = bands_with_lines.plotly_plot()
    assert len(plotly_axis_with_lines.fig.data) == 8  # 2 area traces + 2 boundary traces per band

    area_between = AreaBetweenCurves_DP2(
        x=x,
        y_lower=np.asarray([1.0, 3.0, 2.0], dtype=float),
        y_upper=np.asarray([2.0, 1.0, 5.0], dtype=float),
        params={"color": "cyan", "fill_alpha": 0.3, "label": "between"},
    )
    np.testing.assert_allclose(area_between.y_lower, np.asarray([1.0, 1.0, 2.0], dtype=float))
    np.testing.assert_allclose(area_between.y_upper, np.asarray([2.0, 3.0, 5.0], dtype=float))


def test_regression_numeric_prediction_sigma_bands_returns_expected_plotter() -> None:
    context = _build_regression_numeric_context()
    plotter = regression_numeric.prediction_sigma_bands(
        context=context,
        feature="x",
        locality_technique="kernel",
        n_areas=3,
        sigma_step=0.75,
        opacity_start=0.5,
        opacity_decay=0.6,
        min_opacity=0.08,
        plot_boundary_lines=True,
    )

    assert isinstance(plotter, StdSigmaBands_DP2)
    assert plotter.n_areas == 3
    assert np.isclose(plotter.sigma_step, 0.75)
    assert len(plotter.band_lowers) == 3
    assert len(plotter.band_uppers) == 3
    assert np.all(plotter.std >= 0.0)
    assert plotter.plot_boundary_lines
    # Inner band should be strictly inside outer one.
    assert np.all(plotter.band_lowers[0] >= plotter.band_lowers[1])
    assert np.all(plotter.band_uppers[0] <= plotter.band_uppers[1])


def test_regression_numeric_prediction_sigma_bands_from_fgxplanation_matches_context_builder() -> None:
    context = _build_regression_numeric_context()
    explanation = context.predictions(locality_technique="kernel", grade=0)
    feature_values = np.asarray(context.study_feature_values("x", source="grid"), dtype=float)

    from_explanation = regression_numeric.prediction_sigma_bands_from_fgxplanation(
        explanation=explanation,
        output=0,
        feature_values=feature_values,
        n_areas=2,
        sigma_step=0.7,
        opacity_start=0.4,
        opacity_decay=0.8,
        min_opacity=0.05,
    )
    from_context = regression_numeric.prediction_sigma_bands(
        context=context,
        feature="x",
        locality_technique="kernel",
        grade=0,
        n_areas=2,
        sigma_step=0.7,
        opacity_start=0.4,
        opacity_decay=0.8,
        min_opacity=0.05,
    )

    assert isinstance(from_explanation, StdSigmaBands_DP2)
    np.testing.assert_allclose(from_explanation.mean, from_context.mean)
    np.testing.assert_allclose(from_explanation.std, from_context.std)
    np.testing.assert_allclose(np.asarray(from_explanation.band_opacities), np.asarray(from_context.band_opacities))


def test_regression_categorical_visual_functions_return_expected_plotters() -> None:
    context = _build_regression_categorical_context()

    histogram_plotter = regression_categorical.histogram(context=context, feature="cat")
    real_predictions_plotter = regression_categorical.real_predictions(context=context, feature="cat")
    distribution_plotter = regression_categorical.distribution(context=context, feature="cat")
    individual_plotter = regression_categorical.individual_predictions(context=context, feature="cat")
    average_plotter = regression_categorical.averaging_predictions(context=context, feature="cat")
    prediction_distributions_plotter = regression_categorical.prediction_distributions(
        context=context,
        feature="cat",
        locality_technique="kernel",
    )

    assert isinstance(histogram_plotter, WeightedStackHistogram_DP2)
    assert isinstance(real_predictions_plotter, Scatter_DP2)
    assert isinstance(distribution_plotter, Scatter_DP2)

    assert isinstance(individual_plotter, DP_Collection)
    assert isinstance(individual_plotter.plotters[0], Line_DP2)

    assert isinstance(average_plotter, Scatter_DP2)
    assert isinstance(prediction_distributions_plotter, DP_Collection)
    assert len(prediction_distributions_plotter.plotters) == len(context.study_feature_values("cat", source="grid"))
    assert isinstance(prediction_distributions_plotter.plotters[0], VerticalLineWithDensity_DP2)


def test_classification_numeric_visual_functions_support_output_selection() -> None:
    context = _build_classification_numeric_context()

    real_predictions_plotter = classification_numeric.real_predictions(context=context, feature="x", output="pos")
    average_plotter = classification_numeric.averaging_predictions(
        context=context,
        feature="x",
        output="pos",
        locality_technique="marginal",
    )
    average_marginal_lines = classification_numeric.averaging_predictions(
        context=context,
        feature="x",
        output="pos",
        locality_technique="marginal",
        marginal_bins_as_lines=True,
    )
    average_area_plotter = classification_numeric.averaging_explanation(
        context=context,
        feature="x",
        locality_technique="marginal",
    )
    faded_average_area_plotter = classification_numeric.faded_averaging_explanation(
        context=context,
        feature="x",
        locality_technique="marginal",
    )
    prediction_distributions_plotter = classification_numeric.prediction_distributions(
        context=context,
        feature="x",
        output="pos",
        locality_technique="kernel",
    )

    assert isinstance(real_predictions_plotter, DP_Collection)
    assert len(real_predictions_plotter.plotters) > 0
    for class_plotter in real_predictions_plotter.plotters:
        assert isinstance(class_plotter, Scatter_DP2)
        assert np.all(class_plotter.y >= 0.0)
        assert np.all(class_plotter.y <= 1.0)

    assert isinstance(average_plotter, WeightedColorWidthLine_DP2)
    assert np.all(average_plotter.y >= 0.0)
    assert np.all(average_plotter.y <= 1.0)
    assert isinstance(average_marginal_lines, LineSet_DP2)
    assert len(average_marginal_lines.segments) == context.marginal_bin_count("x")
    assert len(average_marginal_lines.segments) > 0

    assert isinstance(average_area_plotter, AccumulatedArea_DP2)
    area_matrix = np.asarray(average_area_plotter.ys, dtype=float)
    assert np.all(area_matrix >= 0.0)
    assert np.all(area_matrix <= 1.0)
    stacked_weights = np.stack(context.locality_weights(locality_technique="marginal").targets, axis=0).astype(float)
    total_weights = np.sum(stacked_weights, axis=0)
    max_total_weight = float(np.max(total_weights))
    expected_total = total_weights / max_total_weight if max_total_weight > 0.0 else np.zeros_like(total_weights)
    np.testing.assert_allclose(np.sum(area_matrix, axis=0), expected_total, atol=1e-7)
    assert isinstance(faded_average_area_plotter, WeightedOpacityAccumulatedArea_DP2)
    faded_area_matrix = np.asarray(faded_average_area_plotter.ys, dtype=float)
    np.testing.assert_allclose(np.sum(faded_area_matrix, axis=0), np.ones_like(expected_total), atol=1e-7)
    np.testing.assert_allclose(faded_average_area_plotter.point_opacities, expected_total, atol=1e-7)
    assert isinstance(prediction_distributions_plotter, DP_Collection)
    assert len(prediction_distributions_plotter.plotters) == len(context.study_feature_values("x", source="grid"))
    assert isinstance(prediction_distributions_plotter.plotters[0], VerticalLineWithDensity_DP2)


def test_factory_functions_dispatch_by_context_kind_and_feature_type() -> None:
    regression_numeric_context = _build_regression_numeric_context()
    classification_categorical_context = _build_classification_categorical_context()

    histogram_plotter = histogram(regression_numeric_context, feature="x")
    real_predictions_plotter = real_predictions(classification_categorical_context, feature="cat", output="pos")
    distribution_plotter = distribution(classification_categorical_context, feature="cat")
    individual_plotter = individual_predictions(classification_categorical_context, feature="cat", output="pos")
    average_plotter = averaging_predictions(classification_categorical_context, feature="cat", output="pos")
    distributions_plotter = prediction_distributions(
        classification_categorical_context,
        feature="cat",
        output="pos",
        locality_technique="kernel",
    )
    distributions_plotter_3d = prediction_distributions_3d(
        regression_numeric_context,
        feature="x",
        locality_technique="kernel",
    )
    sigma_bands_plotter = prediction_sigma_bands(
        regression_numeric_context,
        feature="x",
        locality_technique="kernel",
        n_areas=2,
    )

    assert isinstance(histogram_plotter, WeightedStackHistogram_DP2)
    assert isinstance(real_predictions_plotter, DP_Collection)
    assert len(real_predictions_plotter.plotters) > 0
    assert all(isinstance(plotter, Scatter_DP2) for plotter in real_predictions_plotter.plotters)
    assert isinstance(distribution_plotter, Scatter_DP2)
    assert isinstance(individual_plotter, DP_Collection)
    assert isinstance(average_plotter, Scatter_DP2)
    assert isinstance(distributions_plotter, DP_Collection)
    assert len(distributions_plotter.plotters) > 0
    assert isinstance(distributions_plotter.plotters[0], VerticalLineWithDensity_DP2)
    assert isinstance(distributions_plotter_3d, ParallelCurveAreas_DP3)
    assert isinstance(sigma_bands_plotter, StdSigmaBands_DP2)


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
