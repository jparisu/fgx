"""Unit tests for the package-private helpers of fgx.explaining."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.summarizing import FeatureKind
from fgx.explaining import _shared
from fgx.explaining.techniquing import build_default_registry
from fgx.mathing.localiting import UniformLocality
from fgx.mathing.localiting.kerneling import Bandwidth, GaussianKernel
from fgx.mathing.localiting.marginalizing import MarginalLocality

# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"\texttt{a_b}", r"$\mathtt{a\_b}$"),
        (r"$\textbf{x}_1$", r"$\mathbf{x}_1$"),
        (r"\textit{two words}", r"$\mathit{two\ words}$"),
        (r"\textsf{l-PDP}", r"$\mathsf{l\text{-}PDP}$"),
    ],
)
def test_latex_text_to_mathtext_rewrites_font_commands(text: str, expected: str) -> None:
    assert _shared.latex_text_to_mathtext(text, "label") == expected


def test_latex_text_to_mathtext_keeps_plain_and_odd_dollar_text() -> None:
    assert _shared.latex_text_to_mathtext("plain_name", "label") == "plain_name"
    assert _shared.latex_text_to_mathtext(r"cost $ \texttt{x}", "label") == r"cost $ \texttt{x}"


def test_latex_text_to_mathtext_unclosed_command_raises() -> None:
    with pytest.raises(ValueError, match="label"):
        _shared.latex_text_to_mathtext(r"\texttt{open", "label")


def test_resolve_axis_labels_and_feature_ticks() -> None:
    assert _shared.resolve_axis_labels(None) == {}
    assert _shared.resolve_axis_labels({"x": r"\texttt{x}"}) == {"x": r"$\mathtt{x}$"}
    assert _shared.resolve_feature_ticks({"m": {1: "Jan"}}) == {"m": {1.0: "Jan"}}
    assert _shared.resolve_feature_ticks(None) == {}
    with pytest.raises(TypeError, match="axis_labels"):
        _shared.resolve_axis_labels({"x": 1})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="feature_ticks"):
        _shared.resolve_feature_ticks({"m": {True: "yes"}})


@pytest.mark.parametrize(("index", "label"), [(0, "a)"), (2, "c)"), (25, "z)"), (26, "aa)")])
def test_panel_letter(index: int, label: str) -> None:
    assert _shared.panel_letter(index) == label


def test_panel_letter_after_two_letters() -> None:
    assert _shared.panel_letter(26 + 26 * 26) == "aaa)"


# ---------------------------------------------------------------------------
# Option validation
# ---------------------------------------------------------------------------


def test_validate_font_size() -> None:
    _shared.validate_font_size("size", None)
    _shared.validate_font_size("size", 9.5)
    with pytest.raises(ValueError, match="size"):
        _shared.validate_font_size("size", 0.0)


def test_validate_choice() -> None:
    assert _shared.validate_choice("mode", "std", ("std", "minmax")) == "std"
    assert _shared.validate_choice("mode", "minmax", ("std", "minmax")) == "minmax"
    with pytest.raises(ValueError, match="'std', 'minmax'"):
        _shared.validate_choice("mode", "STD", ("std", "minmax"))
    with pytest.raises(ValueError, match="mode"):
        _shared.validate_choice("mode", 1, ("std",))


@pytest.mark.parametrize("size", [2, 100, np.int64(30)])
def test_validate_grid_size_accepts_integers(size: int) -> None:
    assert _shared.validate_grid_size(size) == int(size)


@pytest.mark.parametrize(("size", "error"), [(1, ValueError), (2.0, TypeError), (False, TypeError)])
def test_validate_grid_size_rejects(size: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="grid_size"):
        _shared.validate_grid_size(size)


def test_resolve_cyclic_features() -> None:
    assert _shared.resolve_cyclic_features(None) == {}
    assert _shared.resolve_cyclic_features({"mnth": 12, "hour": 24.0}) == {
        "mnth": 12.0,
        "hour": 24.0,
    }
    with pytest.raises(ValueError, match="positive"):
        _shared.resolve_cyclic_features({"mnth": float("inf")})
    with pytest.raises(TypeError, match="real number"):
        _shared.resolve_cyclic_features({"mnth": True})


def test_resolve_categorical_smoothing() -> None:
    assert _shared.resolve_categorical_smoothing(None) == (None, {})
    assert _shared.resolve_categorical_smoothing(0.25) == (0.25, {})
    assert _shared.resolve_categorical_smoothing({"island": 0}) == (None, {"island": 0.0})
    assert _shared.resolve_categorical_smoothing(1) == (1.0, {})  # gamma = 1 accepts 1
    with pytest.raises(ValueError, match="categorical_smoothing"):
        _shared.resolve_categorical_smoothing(float("nan"))
    with pytest.raises(TypeError, match="categorical_smoothing"):
        _shared.resolve_categorical_smoothing("0.1")  # type: ignore[arg-type]


def test_resolve_localities_splits_shared_and_per_feature() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(1.0))
    flat = UniformLocality()
    shared, per_feature = _shared.resolve_localities({"kernel": kernel, "x2": {"uniform": flat}})
    assert shared == {"kernel": kernel}
    assert per_feature == {"x2": {"uniform": flat}}
    assert _shared.resolve_localities(None) == ({}, {})


@pytest.mark.parametrize(
    ("localities", "error"),
    [
        ([("kernel", UniformLocality())], TypeError),
        ({1: UniformLocality()}, TypeError),
        ({"x": {1: UniformLocality()}}, TypeError),
        ({"m": MarginalLocality([np.arange(3.0), np.arange(3.0)])}, ValueError),
    ],
)
def test_resolve_localities_rejects(localities: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="localities"):
        _shared.resolve_localities(localities)  # type: ignore[arg-type]


def test_locality_dimension() -> None:
    assert _shared.locality_dimension(GaussianKernel(Bandwidth.from_diagonal([1.0, 2.0]))) == 2
    assert _shared.locality_dimension(MarginalLocality([np.arange(4.0)])) == 1
    assert _shared.locality_dimension(UniformLocality()) is None


def test_resolve_panel_labels_and_column_titles() -> None:
    assert _shared.resolve_panel_labels(True) is True
    assert _shared.resolve_panel_labels(False) is False
    assert _shared.resolve_panel_labels(["(1)", r"\textbf{2}"]) == ["(1)", r"$\mathbf{2}$"]
    assert _shared.resolve_column_titles(None) is None
    assert _shared.resolve_column_titles(("A", "B")) == ["A", "B"]
    assert _shared.resolve_column_titles([]) == []
    with pytest.raises(TypeError, match="panel_labels"):
        _shared.resolve_panel_labels("ab")
    with pytest.raises(TypeError, match=r"column_titles\[1\]"):
        _shared.resolve_column_titles(["A", 2])  # type: ignore[list-item]


def test_resolve_legend_cell_and_index() -> None:
    assert _shared.resolve_legend_cell(None) is None
    assert _shared.resolve_legend_cell("auto") == (0, -1)
    assert _shared.resolve_legend_cell((0, -1)) == (0, -1)
    assert _shared.resolve_legend_cell([np.int64(1), 2]) == (1, 2)  # type: ignore[arg-type]
    assert _shared.resolve_index(-1, 3, "col") == 2
    assert _shared.resolve_index(0, 1, "col") == 0
    with pytest.raises(TypeError, match="legend_cell"):
        _shared.resolve_legend_cell((0, 1.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="col index 3"):
        _shared.resolve_index(3, 3, "col")


def test_class_key_and_selector_validation() -> None:
    keys = ["a", "b", "c"]
    assert _shared.class_key(keys, None) == "a"
    assert _shared.class_key(keys, "b") == "b"
    assert _shared.class_key(keys, -1) == "c"
    assert _shared.class_key(keys, np.int64(1)) == "b"
    _shared.validate_class_selector(None, keys)
    with pytest.raises(ValueError, match="class_selector"):
        _shared.class_key(keys, "d")
    with pytest.raises(ValueError, match="class_selector"):
        _shared.class_key(keys, 3)
    with pytest.raises(TypeError, match="class_selector"):
        _shared.validate_class_selector(True, keys)


# ---------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("column", "categorical"),
    [
        (pd.Series(["a", "b"]), True),
        (pd.Series(["a", "b"], dtype="category"), True),
        (pd.Series([1, 2], dtype="category"), True),
        (pd.Series([True, False]), True),
        (pd.Series([1.0, 2.0]), False),
        (pd.Series([1, 2]), False),
    ],
)
def test_is_categorical_column(column: pd.Series, categorical: bool) -> None:
    assert _shared.is_categorical_column(column) is categorical


def test_infer_feature_kind() -> None:
    assert _shared.infer_feature_kind(np.array([0.0, 1.0])) is FeatureKind.NUMERICAL
    assert _shared.infer_feature_kind(np.array([1, 2])) is FeatureKind.NUMERICAL
    assert _shared.infer_feature_kind(np.array(["a"])) is FeatureKind.CATEGORICAL
    assert _shared.infer_feature_kind(np.array([True])) is FeatureKind.CATEGORICAL


def test_observed_categories() -> None:
    assert _shared.observed_categories(["b", "a", "b"]) == ["a", "b"]
    assert _shared.observed_categories(np.array([3.0, 1.0, 3.0])) == [1.0, 3.0]
    assert _shared.observed_categories([]) == []
    # Unsortable mixtures keep their first-appearance order.
    assert _shared.observed_categories(["b", 1, "a"]) == ["b", 1, "a"]


def test_category_positions() -> None:
    np.testing.assert_array_equal(
        _shared.category_positions(["b", "a", "b"], ["a", "b"]), [1.0, 0.0, 1.0]
    )
    np.testing.assert_array_equal(_shared.category_positions([2, 1.0], [1.0, 2.0]), [1.0, 0.0])
    positions = _shared.category_positions(["a", "z"], ["a"])
    assert positions[0] == 0.0 and np.isnan(positions[1])
    assert _shared.category_positions([], ["a"]).size == 0


@pytest.mark.parametrize(
    ("value", "label"), [(2.0, "2"), (2.5, "2.5"), ("Dream", "Dream"), (np.int64(3), "3")]
)
def test_category_label(value: object, label: str) -> None:
    assert _shared.category_label(value) == label


def test_bar_edges() -> None:
    assert _shared.bar_edges(1, 0.8) == pytest.approx([-0.4, 0.4])
    assert _shared.bar_edges(2, 1.0) == pytest.approx([-0.5, 0.5, 0.5, 1.5])
    assert _shared.bar_edges(0, 0.8) == pytest.approx([-0.4])


# ---------------------------------------------------------------------------
# Contexts and data
# ---------------------------------------------------------------------------


def _context(features: list[str] | None = None) -> ExplanationContext:
    dataset = pd.DataFrame({"x": np.linspace(0.0, 1.0, 12), "g": ["a", "b", "c"] * 4})
    base = RegressionBaseConfiguration(
        model=lambda frame: frame["x"].to_numpy(float), dataset=dataset
    )
    configurations = [
        NumericalFeatureConfiguration.from_default(dataset, feature, n_points=5)
        for feature in features or []
    ]
    return ExplanationContext(ConfigurationContext(base, configurations))


def test_normalize_techniques() -> None:
    names, params = _shared.normalize_techniques(["PDP", ("l-PDP", {"linewidth": 1.0})])
    assert names == ["PDP", "l-PDP"]
    assert params == {"PDP": None, "l-PDP": {"linewidth": 1.0}}


def test_normalize_techniques_wraps_a_single_name() -> None:
    assert _shared.normalize_techniques("l-PDP") == (["l-PDP"], {"l-PDP": None})
    assert _shared.normalize_techniques(("PDP",)) == (["PDP"], {"PDP": None})


def test_normalize_techniques_rejects_no_technique() -> None:
    with pytest.raises(ValueError, match="give at least one technique"):
        _shared.normalize_techniques([])


@pytest.mark.parametrize(
    ("features", "names"),
    [
        ("x1", ["x1"]),
        (["x1", "x2"], ["x1", "x2"]),
        (0, ["0"]),
        ([0, np.int64(1), "x"], ["0", "1", "x"]),
    ],
)
def test_normalize_features(features: object, names: list[str]) -> None:
    assert _shared.normalize_features(features) == names


def test_normalize_features_allows_no_feature_edge_case() -> None:
    assert _shared.normalize_features(None, allow_empty=True) == []
    assert _shared.normalize_features([], allow_empty=True) == []


@pytest.mark.parametrize("features", [[], (), None])
def test_normalize_features_rejects_no_feature(features: object) -> None:
    with pytest.raises(ValueError, match="give at least one feature"):
        _shared.normalize_features(features)


def test_feature_column_finds_string_and_integer_labels() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0], 0: [3.0, 4.0]})
    assert _shared.feature_column(frame, "x").tolist() == [1.0, 2.0]
    assert _shared.feature_column(frame, "0").tolist() == [3.0, 4.0]


def test_feature_column_prefers_an_exact_label_edge_case() -> None:
    frame = pd.DataFrame({0: [1.0], "0": [2.0]})
    assert _shared.feature_column(frame, "0").tolist() == [2.0]


def test_feature_column_rejects_missing_and_duplicated_columns() -> None:
    with pytest.raises(KeyError):
        _shared.feature_column(pd.DataFrame({"x": [1.0]}), "y")
    with pytest.raises(ValueError, match="more than one"):
        _shared.feature_column(pd.DataFrame([[1.0, 2.0]], columns=["x", "x"]), "x")


def test_normalize_source() -> None:
    context = _context()
    assert _shared.normalize_source(context) == ({"dataset": context}, None)
    assert _shared.normalize_source({"train": context}) == ({"train": context}, None)
    explanation = _context(["x"]).generate("uniform")
    assert _shared.normalize_source({"PDP": explanation}) == (
        {"dataset": None},
        {"PDP": explanation},
    )
    with pytest.raises(ValueError, match="empty"):
        _shared.normalize_source({})
    with pytest.raises(TypeError, match="values"):
        _shared.normalize_source({"a": context, "b": explanation})
    with pytest.raises(TypeError, match="source"):
        _shared.normalize_source([context])  # type: ignore[arg-type]


def test_dataframe_of() -> None:
    context = _context()
    base = context.configuration_context.base_configuration
    assert _shared.dataframe_of(base) is base.dataset
    array_base = RegressionBaseConfiguration(model=lambda x: x, dataset=np.arange(3.0))
    frame = _shared.dataframe_of(array_base)
    assert list(frame.columns) == ["feature_0"] and frame.shape == (3, 1)


def test_build_feature_configuration() -> None:
    frame = _context().configuration_context.reference_dataframe()
    numerical = _shared.build_feature_configuration(frame, "x", False, n_points=4, period=1.0)
    assert isinstance(numerical, NumericalFeatureConfiguration)
    assert len(numerical.feature_values) == 4 and numerical.period == 1.0
    categorical = _shared.build_feature_configuration(frame, "g", True, smoothing=0.5)
    assert isinstance(categorical, CategoricalFeatureConfiguration)
    assert categorical.smoothing == 0.5
    default = _shared.build_feature_configuration(frame, "g", True)
    assert isinstance(default, CategoricalFeatureConfiguration)
    with pytest.raises(ValueError, match="not numeric"):
        _shared.build_feature_configuration(frame, "g", False)


def test_configured_feature_and_studies_only() -> None:
    single = _context(["x"])
    assert (
        _shared.configured_feature(single, "x")
        is (single.configuration_context.feature_configurations[0])
    )
    assert _shared.configured_feature(single, "g") is None
    assert _shared.studies_only(single, "x") is True
    assert _shared.studies_only(_context(), "x") is False


def test_copy_with_localities_shares_predictions_and_keeps_source() -> None:
    source = _context(["x"])
    custom = GaussianKernel(Bandwidth.from_value(2.0))
    source.locality_context.registry.register("wide", custom, aliases=["w"])
    override = UniformLocality()

    copy = _shared.copy_with_localities(source, {"kernel": override})

    assert copy.prediction_context is source.prediction_context
    assert copy.configuration_context is source.configuration_context
    assert copy.locality_context.registry.get("w") is custom
    assert copy.locality_context.registry.get("kernel") is override
    assert source.locality_context.registry.get("kernel") is not override


def test_replace_localities() -> None:
    context = _context(["x"])
    flat = UniformLocality()
    _shared.replace_localities(context, {"kernel": flat, "new": flat})
    assert context.locality_context.registry.get("kernel") is flat
    assert context.locality_context.registry.get("new") is flat
    _shared.replace_localities(context, {})
    with pytest.raises(TypeError):
        _shared.replace_localities(context, {"bad": 1.0})  # type: ignore[dict-item]


def test_finite_max() -> None:
    assert _shared.finite_max([1.0, np.nan, 3.0]) == 3.0
    assert _shared.finite_max(np.array([[2.0], [-np.inf]])) == 2.0
    assert _shared.finite_max([np.nan]) == 0.0
    with pytest.raises(ValueError):
        _shared.finite_max(["a"])


# ---------------------------------------------------------------------------
# Name validation
# ---------------------------------------------------------------------------


def test_validate_techniques() -> None:
    registry = build_default_registry()
    _shared.validate_techniques(["PDP", "lpdp"], registry)  # names and aliases
    _shared.validate_techniques([], registry)
    with pytest.raises(ValueError, match="registered techniques: PDP"):
        _shared.validate_techniques(["PDP", "nope"], registry)


def test_validate_technique_params_accepts_default_param_names() -> None:
    registry = build_default_registry()
    params = {
        "PDP": {"show_ice": False, "line_color": "black"},
        "lpdp": {"ice_mode": "width"},  # an alias
        "l-PDP-class": {"scale_by_reliability": True},
        "raw": None,
    }
    _shared.validate_technique_params(params, registry)
    _shared.validate_technique_params({"PDP": {}}, registry)


def test_validate_technique_params_names_the_unknown_and_valid_params() -> None:
    registry = build_default_registry()
    with pytest.raises(ValueError, match=r"unknown param\(s\) \['show_ices'\] for technique 'PDP'"):
        _shared.validate_technique_params({"PDP": {"show_ices": False}}, registry)
    with pytest.raises(ValueError, match="valid params: alpha, color, palette, size"):
        _shared.validate_technique_params({"raw": {"colour": "red"}}, registry)


def test_validate_technique_params_rejects_params_that_are_not_a_mapping() -> None:
    with pytest.raises(TypeError, match="must be a dict"):
        _shared.validate_technique_params({"PDP": ["show_ice"]}, build_default_registry())  # type: ignore[dict-item]


def test_validate_features() -> None:
    context = _context(["x"])
    _shared.validate_features(["x", "g"], {"d": context}, None)
    _shared.validate_features(["x"], {"d": None}, {"PDP": context.generate("uniform")})
    with pytest.raises(ValueError, match="not in dataset 'd'"):
        _shared.validate_features(["y"], {"d": context}, None)
    with pytest.raises(ValueError, match="explanation grid"):
        _shared.validate_features(["g"], {"d": None}, {"PDP": context.generate("uniform")})


# ---------------------------------------------------------------------------
# Figure decorations
# ---------------------------------------------------------------------------

import matplotlib.pyplot as plt  # noqa: E402

from fgx.visualizing.elementing.canvasing import MatplotlibCanvas, PlotlyCanvas  # noqa: E402


@pytest.fixture
def axes_pair():  # type: ignore[no-untyped-def]
    figure, (left, right) = plt.subplots(1, 2)
    yield MatplotlibCanvas(left), MatplotlibCanvas(right)
    plt.close(figure)


def test_set_x_ticks_matplotlib(axes_pair) -> None:  # type: ignore[no-untyped-def]
    left, _ = axes_pair
    _shared.set_x_ticks(left, {0.0: "a", 2.0: "c"})
    assert list(left.ax().get_xticks()) == [0.0, 2.0]
    assert [tick.get_text() for tick in left.ax().get_xticklabels()] == ["a", "c"]
    _shared.set_x_ticks(left, {})
    assert list(left.ax().get_xticks()) == []


@pytest.mark.plotly
def test_set_x_ticks_plotly() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    canvas = PlotlyCanvas(go.Figure())
    _shared.set_x_ticks(canvas, {1.0: "Jan"})
    assert canvas.fig().layout.xaxis.tickvals == (1.0,)
    assert canvas.fig().layout.xaxis.ticktext == ("Jan",)


def test_matplotlib_axes_skips_other_canvases(axes_pair) -> None:  # type: ignore[no-untyped-def]
    left, right = axes_pair
    assert _shared.matplotlib_axes([left, None, right]) == [left.ax(), right.ax()]
    assert _shared.matplotlib_axes([]) == []


def test_resize_legend(axes_pair) -> None:  # type: ignore[no-untyped-def]
    left, right = axes_pair
    left.ax().plot([0, 1], [0, 1], label="line")
    left.ax().legend(title="t")
    _shared.resize_legend(left.ax(), 15.0)
    legend = left.ax().get_legend()
    assert legend.get_texts()[0].get_fontsize() == 15.0
    assert legend.get_title().get_fontsize() == 15.0
    _shared.resize_legend(right.ax(), 15.0)  # no legend: nothing to do
    assert right.ax().get_legend() is None


def test_single_matplotlib_legend_gathers_unique_entries(axes_pair) -> None:  # type: ignore[no-untyped-def]
    left, right = axes_pair
    left.ax().plot([0, 1], [0, 1], label="a")
    left.ax().legend()
    right.ax().fill_between([0, 1], [0, 0], [1, 1], label="b")
    right.ax().plot([0, 1], [1, 0], label="a")
    _shared.single_matplotlib_legend([left, right], right)
    assert left.ax().get_legend() is None
    texts = [text.get_text() for text in right.ax().get_legend().get_texts()]
    assert texts == ["a", "b"]


def test_single_matplotlib_legend_without_entries(axes_pair) -> None:  # type: ignore[no-untyped-def]
    left, right = axes_pair
    left.ax().plot([0, 1], [0, 1])
    _shared.single_matplotlib_legend([left, right], left)
    assert left.ax().get_legend() is None and right.ax().get_legend() is None


def test_matplotlib_panel_labels(axes_pair) -> None:  # type: ignore[no-untyped-def]
    left, right = axes_pair
    _shared.matplotlib_panel_labels([left, None, right], ["a)", "b)", "c)", "d)"], 14.0)
    assert left.ax().get_ylabel() == "a)"
    assert right.ax().get_ylabel() == "c)"
    assert left.ax().yaxis.label.get_rotation() == 0.0
    _shared.matplotlib_panel_labels([left], [], "large")
    assert left.ax().get_ylabel() == "a)"


def test_share_distribution_y_matplotlib(axes_pair) -> None:  # type: ignore[no-untyped-def]
    left, right = axes_pair
    left.ax().bar([0], [4.0])
    right.ax().bar([0], [8.0])
    _shared.share_distribution_y_matplotlib([left, right, None], 0.2)
    assert left.ax().get_ylim() == right.ax().get_ylim() == pytest.approx((0.0, 10.0))
    _shared.share_distribution_y_matplotlib([left], 0.0)  # no headroom
    assert left.ax().get_ylim() == pytest.approx((0.0, 4.0))


def test_share_distribution_y_matplotlib_empty_cells_keep_limits(axes_pair) -> None:  # type: ignore[no-untyped-def]
    left, _ = axes_pair
    before = left.ax().get_ylim()
    _shared.share_distribution_y_matplotlib([left], 0.1)  # nothing drawn
    assert left.ax().get_ylim() == before
    _shared.share_distribution_y_matplotlib([object()], 0.1)  # type: ignore[list-item]  # ignored


@pytest.mark.plotly
def test_share_distribution_y_plotly() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    first, second, empty = (PlotlyCanvas(go.Figure()) for _ in range(3))
    first.fig().update_yaxes(range=[0.0, 3.0])
    second.fig().update_yaxes(range=[0.0, 7.0])
    _shared.share_distribution_y_plotly([first, second, empty, None])
    assert first.fig().layout.yaxis.range == (0.0, 7.0)
    assert empty.fig().layout.yaxis.range == (0.0, 7.0)
    lone = PlotlyCanvas(go.Figure())
    _shared.share_distribution_y_plotly([lone])  # no range anywhere: unchanged
    assert lone.fig().layout.yaxis.range is None


@pytest.mark.plotly
def test_plotly_figure_decorations() -> None:
    pytest.importorskip("plotly")
    from plotly.subplots import make_subplots

    figure = make_subplots(rows=2, cols=2)
    _shared.place_plotly_legend(figure, (0, 1))
    top_right = figure.get_subplot(1, 2)
    assert figure.layout.legend.x == pytest.approx(top_right.xaxis.domain[1])
    _shared.plotly_panel_labels(figure, ["a)", "b)"], 15.0)
    _shared.plotly_column_titles(figure, ["L", "R"], 15.0)
    annotations = figure.layout.annotations
    assert [annotation.text for annotation in annotations] == ["a)", "b)", "L", "R"]
    assert annotations[1].yref == "y3 domain" and annotations[3].xref == "x2 domain"
    assert figure.layout.margin.l >= 90 and figure.layout.margin.t >= 25
    _shared.plotly_column_titles(figure, [], 15.0)
    assert len(figure.layout.annotations) == 4
    with pytest.raises(ValueError):  # plotly rejects a cell outside the grid
        _shared.place_plotly_legend(figure, (5, 5))


def test_close_figure_closes_the_pyplot_figure() -> None:
    figure, axes = plt.subplots()
    assert _shared.close_figure(MatplotlibCanvas(axes)) is True
    assert not plt.fignum_exists(figure.number)


def test_close_figure_of_a_closed_figure_edge_case() -> None:
    figure, axes = plt.subplots()
    plt.close(figure)
    assert _shared.close_figure(MatplotlibCanvas(axes)) is True
    assert not plt.fignum_exists(figure.number)


@pytest.mark.plotly
def test_close_figure_leaves_plotly_alone() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    assert _shared.close_figure(PlotlyCanvas(go.Figure())) is False


# ---------------------------------------------------------------------------
# Kernel options
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [1, 0.25, 4.0])
def test_validate_bandwidth_factor_returns_a_float(factor: float) -> None:
    value = _shared.validate_bandwidth_factor(factor)
    assert value == float(factor)
    assert isinstance(value, float)


def test_validate_bandwidth_factor_accepts_numpy_numbers_edge_case() -> None:
    assert _shared.validate_bandwidth_factor(np.float32(0.5)) == 0.5


@pytest.mark.parametrize(
    ("factor", "error"),
    [
        (0.0, ValueError),
        (-2.0, ValueError),
        (np.nan, ValueError),
        (True, TypeError),
        ("1", TypeError),
    ],
)
def test_validate_bandwidth_factor_rejects_invalid_values(
    factor: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="bandwidth_factor"):
        _shared.validate_bandwidth_factor(factor)


def test_build_feature_configuration_passes_the_kernel_options() -> None:
    frame = _context().configuration_context.reference_dataframe()
    numerical = _shared.build_feature_configuration(
        frame, "x", False, n_points=4, kernel="epanechnikov", bandwidth_factor=2.0
    )
    assert isinstance(numerical, NumericalFeatureConfiguration)
    assert numerical.kernel == "epanechnikov"
    assert numerical.bandwidth_factor == 2.0
    default = _shared.build_feature_configuration(frame, "x", False, n_points=4)
    assert isinstance(default, NumericalFeatureConfiguration)
    assert (default.kernel, default.bandwidth_factor) == ("gaussian", 1.0)
    # A categorical feature has no numerical kernel: the options do not apply.
    categorical = _shared.build_feature_configuration(frame, "g", True, kernel="uniform")
    assert isinstance(categorical, CategoricalFeatureConfiguration)
    with pytest.raises(ValueError, match="kernel"):
        _shared.build_feature_configuration(frame, "x", False, kernel="cosine")
