"""Tests for the Canvas: one explanation figure of one feature."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ExplanationConfiguration  # noqa: E402
from fgx.coring.configuring.basing import (  # noqa: E402
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402
from fgx.explaining import Canvas, IceLayer, MeanLayer  # noqa: E402
from fgx.explaining.layering import build_default_registry  # noqa: E402
from fgx.mathing.localiting import UniformLocality  # noqa: E402
from fgx.visualizing import MatplotlibPanel  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x1": np.linspace(0.0, 6.0, 30),
            "x2": np.linspace(-1.0, 1.0, 30),
            "g": ["a", "b", "c"] * 10,
        }
    )


def _model(frame: pd.DataFrame) -> np.ndarray:
    return np.sin(frame["x1"].to_numpy(float)) + frame["x2"].to_numpy(float)


@pytest.fixture
def base() -> RegressionBaseConfiguration:
    return RegressionBaseConfiguration(_model, _data())


@pytest.fixture
def context(base: RegressionBaseConfiguration) -> ExplanationContext:
    feature = NumericalFeatureConfiguration.from_default(_data(), "x1", grid_size=10)
    return ExplanationContext(ExplanationConfiguration(base, [feature]))


@pytest.fixture(autouse=True)
def _close_figures():  # type: ignore[no-untyped-def]
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_canvas_resolves_names_pairs_and_layers(context: ExplanationContext) -> None:
    canvas = Canvas(context, ["l-ICE", ("l-PDP", {"linewidth": 1.0}), MeanLayer("uniform")])
    assert canvas.label() == "l-ICE + l-PDP + MeanLayer(uniform)"
    assert [type(layer).__name__ for layer in canvas.layers()] == [
        "IceLayer",
        "MeanLayer",
        "MeanLayer",
    ]
    assert canvas.layers()[1].style()["linewidth"] == 1.0
    assert canvas.feature() == "x1"
    assert canvas.context() is context


def test_canvas_takes_a_single_technique(context: ExplanationContext) -> None:
    canvas = Canvas(context, "PDP")
    assert canvas.label() == "PDP"
    assert canvas.draws_one_class() is True
    assert canvas.drawn_class() is None  # a regression model draws no class


def test_canvas_band_mode_applies_to_bands_without_a_mode_edge_case(
    context: ExplanationContext,
) -> None:
    canvas = Canvas(context, ["l-PDP-std", ("PDP-std", {"mode": "std"})], band_mode="minmax")
    assert [layer.style()["mode"] for layer in canvas.layers()] == ["minmax", "std"]


def test_canvas_uses_a_registry_of_its_own(context: ExplanationContext) -> None:
    registry = build_default_registry()
    registry.register("thin-ice", IceLayer("uniform", {"linewidth": 0.2}))
    canvas = Canvas(context, "thin-ice", registry=registry)
    assert canvas.layers()[0].style()["linewidth"] == 0.2


@pytest.mark.parametrize(
    ("techniques", "error"),
    [
        ("all", ValueError),
        ([], ValueError),
        (("PDP", ["alpha"]), TypeError),
        (3, TypeError),
        (("ICE", {"ice_alpha": 0.1}), ValueError),
    ],
)
def test_canvas_rejects_unknown_or_malformed_techniques(
    context: ExplanationContext, techniques: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        Canvas(context, techniques)  # type: ignore[arg-type]


def test_canvas_needs_a_context_of_one_feature(base: RegressionBaseConfiguration) -> None:
    features = [
        NumericalFeatureConfiguration.from_default(_data(), name, grid_size=4)
        for name in ("x1", "x2")
    ]
    two = ExplanationContext(ExplanationConfiguration(base, features))
    with pytest.raises(ValueError, match="exactly one feature"):
        Canvas(two, "PDP")
    with pytest.raises(TypeError):
        Canvas("x1", "PDP")  # type: ignore[arg-type]


def test_canvas_rejects_a_class_the_model_does_not_have(context: ExplanationContext) -> None:
    with pytest.raises((TypeError, ValueError)):
        Canvas(context, "PDP", class_selector=5)


def test_canvas_names_the_class_it_draws() -> None:
    data = _data()

    def classifier(frame: pd.DataFrame) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-frame["x2"].to_numpy(float)))
        return np.column_stack([p, 1.0 - p])

    base = ClassificationBaseConfiguration(classifier, data, class_names=["yes", "no"])
    canvas = Canvas.from_default(base, "x2", ["ICE", "PDP"], class_selector="no")
    assert canvas.drawn_class() == "no"
    assert Canvas.from_default(base, "x2", "PDP-class").drawn_class() is None


# ---------------------------------------------------------------------------
# from_default
# ---------------------------------------------------------------------------


def test_from_default_builds_the_default_context(base: RegressionBaseConfiguration) -> None:
    canvas = Canvas.from_default(base, "x1", ["ICE", "PDP"], grid_size=7)
    configuration = canvas.context().configuration
    assert len(configuration.feature_configurations[0].feature_values) == 7
    assert set(configuration.locality_configurations) == {"uniform", "marginal", "kernel"}


def test_from_default_studies_every_integer_of_an_integer_feature() -> None:
    data = pd.DataFrame({"weekday": np.tile(np.arange(7), 4), "x": np.linspace(0.0, 1.0, 28)})
    base = RegressionBaseConfiguration(lambda frame: frame["x"].to_numpy(float), data)
    canvas = Canvas.from_default(base, "weekday", "PDP")
    values = canvas.context().configuration.feature_configurations[0].feature_values
    np.testing.assert_array_equal(values, np.arange(7.0))


def test_from_default_reads_categories_and_extra_localities(
    base: RegressionBaseConfiguration,
) -> None:
    canvas = Canvas.from_default(base, "g", "PDP", localities={"flat": UniformLocality()})
    assert list(canvas.context().configuration.feature_configurations[0].feature_values) == [
        "a",
        "b",
        "c",
    ]
    assert "flat" in canvas.context().configuration.locality_configurations


def test_from_default_rejects_bad_options(base: RegressionBaseConfiguration) -> None:
    with pytest.raises(ValueError, match="not in the dataset"):
        Canvas.from_default(base, "missing", "PDP")
    with pytest.raises(ValueError, match="grid_size"):
        Canvas.from_default(base, "x1", "PDP", grid_size=1)
    with pytest.raises(TypeError, match="BaseConfiguration"):
        Canvas.from_default("base", "x1", "PDP")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cyclic"):
        Canvas.from_default(base, "g", "PDP", cyclic_features={"g": 3.0})


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def test_draw_on_matplotlib_axes_of_your_own(context: ExplanationContext) -> None:
    figure, (left, right) = plt.subplots(1, 2)
    Canvas(context, ["ICE", "PDP"]).draw(left)
    right.plot([0, 1], [0, 1])
    assert len(left.collections) == 1  # the ICE bundle
    assert len(left.lines) == 1  # the PDP


def test_draw_on_a_panel(context: ExplanationContext) -> None:
    figure, axes = plt.subplots()
    Canvas(context, "raw").draw(MatplotlibPanel(axes))
    assert len(axes.collections) == 1


def test_draw_in_a_cell_of_a_plotly_subplot_figure(context: ExplanationContext) -> None:
    subplots = pytest.importorskip("plotly.subplots")
    figure = subplots.make_subplots(rows=1, cols=2)
    Canvas(context, ["ICE", "PDP"]).draw(figure, row=1, col=2)
    assert {trace.xaxis for trace in figure.data} == {"x2"}


def test_draw_on_a_plain_plotly_figure_edge_case(context: ExplanationContext) -> None:
    go = pytest.importorskip("plotly.graph_objects")
    figure = go.Figure()
    Canvas(context, "PDP").draw(figure)
    assert len(figure.data) == 1


def test_draw_categorical_feature_names_its_ticks(base: RegressionBaseConfiguration) -> None:
    figure, axes = plt.subplots()
    Canvas.from_default(base, "g", ["raw", "PDP"]).draw(axes)
    assert [label.get_text() for label in axes.get_xticklabels()] == ["a", "b", "c"]


def test_draw_rejects_unknown_targets_and_lonely_cells(context: ExplanationContext) -> None:
    canvas = Canvas(context, "PDP")
    with pytest.raises(TypeError, match="target"):
        canvas.draw("axes")
    figure, axes = plt.subplots()
    with pytest.raises(ValueError, match="both"):
        canvas.draw(axes, row=1)
    with pytest.raises(ValueError, match="plotly"):
        canvas.draw(axes, row=1, col=1)


# ---------------------------------------------------------------------------
# New figures
# ---------------------------------------------------------------------------


def test_figure_labels_the_axes(context: ExplanationContext) -> None:
    figure = Canvas(context, ["ICE", "PDP"]).figure(width=5.0, height=3.0)
    axes = figure.axes[0]
    assert axes.get_xlabel() == "x1"
    assert axes.get_ylabel() == "ICE + PDP"
    assert tuple(figure.get_size_inches()) == (5.0, 3.0)


def test_figure_on_plotly(context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    figure = Canvas(context, ["ICE", "PDP"]).figure(backend="plotly")
    assert len(figure.data) == 2
    assert figure.layout.width == 600


def test_save_and_to_bytes_close_their_figure(context: ExplanationContext, tmp_path: Path) -> None:
    canvas = Canvas(context, "PDP")
    canvas.save(tmp_path / "pdp.png")
    assert (tmp_path / "pdp.png").read_bytes().startswith(PNG_MAGIC)
    assert canvas.to_bytes("png").startswith(PNG_MAGIC)
    assert plt.get_fignums() == []


def test_html_export_on_plotly_edge_case(context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    assert b"<html>" in Canvas(context, "PDP").to_bytes("html", backend="plotly")


def test_new_figure_rejects_an_unknown_backend(context: ExplanationContext) -> None:
    with pytest.raises(ValueError, match="backend"):
        Canvas(context, "PDP").figure(backend="svg")


# ---------------------------------------------------------------------------
# Checks when the canvas is built
# ---------------------------------------------------------------------------


def test_canvas_checks_every_layer_when_built(regression_context: ExplanationContext) -> None:
    single = ExplanationContext(
        ExplanationConfiguration(
            regression_context.configuration.base_configuration,
            regression_context.configuration.feature_configurations[:1],
        )
    )

    with pytest.raises(ValueError, match="'gauss' locality"):
        Canvas(single, ["PDP", MeanLayer("gauss")])


def test_canvas_rejects_a_class_technique_on_a_regression() -> None:
    data = pd.DataFrame({"x1": np.linspace(0.0, 1.0, 20)})
    base = RegressionBaseConfiguration(lambda X: X["x1"].to_numpy(), data)

    with pytest.raises(ValueError, match="model is a regression"):
        Canvas.from_default(base, "x1", "l-PDP-class")


def test_canvas_rejects_categorical_smoothing_naming_its_numerical_feature() -> None:
    data = pd.DataFrame({"x1": np.linspace(0.0, 1.0, 20)})
    base = RegressionBaseConfiguration(lambda X: X["x1"].to_numpy(), data)

    with pytest.raises(ValueError, match=r"numerical feature\(s\) \['x1'\]"):
        Canvas.from_default(base, "x1", "l-PDP", categorical_smoothing={"x1": 0.2})


def test_canvas_takes_the_options_of_a_grid_for_other_features() -> None:
    data = pd.DataFrame({"x1": np.linspace(0.0, 1.0, 24), "mnth": np.tile(np.arange(1.0, 13.0), 2)})
    base = RegressionBaseConfiguration(lambda X: X["x1"].to_numpy(), data)
    options = {"cyclic_features": {"mnth": 12}, "categorical_smoothing": 0.2}

    canvas = Canvas.from_default(base, "x1", "l-PDP", **options)
    month = Canvas.from_default(base, "mnth", "l-PDP", **options)

    assert canvas.feature() == "x1"
    assert month.context().configuration.locality("kernel").locality.periods == (12.0,)


@pytest.mark.parametrize(
    "option",
    [
        {"cyclic_features": {"month": 12}},
        {"categorical_features": "isle"},
        {"categorical_smoothing": {"isle": 0.2}},
        {"localities": {"x9": {"kernel": UniformLocality()}}},
    ],
)
def test_canvas_rejects_options_naming_no_column(option: dict[str, object]) -> None:
    data = pd.DataFrame({"x1": np.linspace(0.0, 1.0, 20)})
    base = RegressionBaseConfiguration(lambda X: X["x1"].to_numpy(), data)

    with pytest.raises(ValueError, match="not columns of the dataset"):
        Canvas.from_default(base, "x1", "l-PDP", **option)  # type: ignore[arg-type]


def test_canvas_takes_per_feature_localities_edge_case() -> None:
    data = pd.DataFrame({"x1": np.linspace(0.0, 1.0, 20)})
    base = RegressionBaseConfiguration(lambda X: X["x1"].to_numpy(), data)

    canvas = Canvas.from_default(base, "x1", "PDP", localities={"x1": {"flat": UniformLocality()}})

    assert "flat" in canvas.context().configuration.locality_configurations


def test_canvas_accepts_categorical_smoothing_of_a_categorical_feature() -> None:
    data = pd.DataFrame({"x1": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]})
    base = RegressionBaseConfiguration(lambda X: X["x1"].to_numpy(dtype=float), data)

    canvas = Canvas.from_default(
        base, "x1", "l-PDP", categorical_features="x1", categorical_smoothing=0.2
    )

    assert canvas.context().configuration.locality("kernel").locality.lambdas == (0.2,)


def test_building_a_canvas_does_not_call_the_model_edge_case() -> None:
    calls: list[int] = []

    def model(X: pd.DataFrame) -> np.ndarray:
        calls.append(len(X))
        return X["x1"].to_numpy()

    data = pd.DataFrame({"x1": np.linspace(0.0, 1.0, 20)})
    Canvas.from_default(RegressionBaseConfiguration(model, data), "x1", ["ICE", "l-PDP"])

    assert calls == []


def test_canvas_options_are_keyword_only(context: ExplanationContext) -> None:
    with pytest.raises(TypeError, match="positional"):
        Canvas(context, "PDP", "class_1")  # type: ignore[misc]


def test_canvas_save_passes_export_options(context: ExplanationContext, tmp_path: Path) -> None:
    canvas = Canvas(context, "PDP")

    canvas.save(tmp_path / "small.png", dpi=40)
    canvas.save(tmp_path / "large.png", dpi=120)

    assert (tmp_path / "small.png").stat().st_size < (tmp_path / "large.png").stat().st_size
