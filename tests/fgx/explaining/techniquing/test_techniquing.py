"""Unit tests for techniques and the technique registry."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ExplanationConfiguration  # noqa: E402
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402
from fgx.coring.configuring.localiting import (  # noqa: E402
    LocalityConfiguration,
    default_localities,
)
from fgx.coring.summarizing import ExplanationSummary, FeatureKind  # noqa: E402
from fgx.explaining.techniquing import (  # noqa: E402
    ComparisonTechnique,
    LocalPDPTechnique,
    MarginalPDPTechnique,
    PDPTechnique,
    RawDataTechnique,
    RenderRequest,
    SummarySource,
    Technique,
    build_default_registry,
)
from fgx.visualizing import MatplotlibCanvas  # noqa: E402


def _single_feature_context(regression_context: ExplanationContext) -> ExplanationContext:
    base = regression_context.configuration.base_configuration
    single = ExplanationConfiguration(
        base, [NumericalFeatureConfiguration.from_default(base.dataset, "x1", n_bins=8)]
    )
    return ExplanationContext(single)


def _source(context: ExplanationContext) -> SummarySource:
    def summary_fn(locality: str, class_selector: str | int | None) -> ExplanationSummary:
        return ExplanationSummary(context.generate(locality), "x1", class_selector)

    return SummarySource(summary_fn, list)


def _canvas() -> tuple[object, MatplotlibCanvas]:
    fig, ax = plt.subplots()
    return fig, MatplotlibCanvas(ax)


def _drawn(ax: object) -> int:
    return len(ax.lines) + len(ax.collections)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# expectation techniques draw ICE + mean
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("technique", [PDPTechnique(), MarginalPDPTechnique(), LocalPDPTechnique()])
def test_expectation_techniques_draw_something(
    technique: Technique, regression_context: ExplanationContext
) -> None:
    context = _single_feature_context(regression_context)
    fig, canvas = _canvas()
    try:
        request = RenderRequest(source=_source(context))
        technique.render(request, canvas, "matplotlib")
        assert _drawn(canvas.ax()) > 1  # ICE lines plus a mean curve
    finally:
        plt.close(fig)


def test_local_pdp_accepts_custom_ice_widths(regression_context: ExplanationContext) -> None:
    context = _single_feature_context(regression_context)
    fig, canvas = _canvas()
    try:
        request = RenderRequest(source=_source(context))
        LocalPDPTechnique().render(
            request, canvas, "matplotlib", {"ice_min_width": 0.5, "ice_max_width": 5.0}
        )
        assert _drawn(canvas.ax()) > 1  # width-mode ICE lines plus a mean curve
    finally:
        plt.close(fig)


def test_pdp_can_hide_ice_and_show_band(regression_context: ExplanationContext) -> None:
    context = _single_feature_context(regression_context)
    fig, canvas = _canvas()
    try:
        request = RenderRequest(source=_source(context))
        PDPTechnique().render(request, canvas, "matplotlib", {"show_ice": False, "show_band": True})
        assert len(canvas.ax().collections) >= 1  # band area(s)
    finally:
        plt.close(fig)


def test_comparison_technique_draws_three_curves(regression_context: ExplanationContext) -> None:
    context = _single_feature_context(regression_context)
    fig, canvas = _canvas()
    try:
        ComparisonTechnique().render(RenderRequest(source=_source(context)), canvas, "matplotlib")
        # PDP and m-PDP are plain lines; the l-PDP line is width-weighted (a collection).
        assert len(canvas.ax().lines) == 2
        assert len(canvas.ax().collections) >= 1
    finally:
        plt.close(fig)


def test_raw_data_technique_draws_scatter() -> None:
    fig, canvas = _canvas()
    try:
        request = RenderRequest(raw_x=np.array([0.0, 1.0, 2.0]), raw_y=np.array([1.0, 0.0, 1.0]))
        RawDataTechnique().render(request, canvas, "matplotlib")
        assert len(canvas.ax().collections) == 1
    finally:
        plt.close(fig)


def test_raw_data_class_colors_follow_class_order() -> None:
    from fgx.explaining.techniquing import RawDataTechnique as _RDT

    classes = ["a", "b", "c"]
    colors_ab = _RDT._class_colors(np.array(["b", "a"]), classes, "tab10")
    colors_ba = _RDT._class_colors(np.array(["a", "b"]), classes, "tab10")
    # "a" keeps the same color regardless of its position in the data.
    assert colors_ab[1] == colors_ba[0]
    assert colors_ab[0] == colors_ba[1]


def test_raw_data_colors_by_class() -> None:
    fig, canvas = _canvas()
    try:
        request = RenderRequest(
            raw_x=np.array([0.0, 1.0, 2.0]),
            raw_y=np.array([0.1, 0.9, 0.5]),
            raw_classes=np.array(["a", "b", "a"]),
        )
        RawDataTechnique().render(request, canvas, "matplotlib")
        assert len(canvas.ax().collections) == 1
    finally:
        plt.close(fig)


def test_locality_names() -> None:
    assert PDPTechnique().locality_name() == "uniform"
    assert LocalPDPTechnique().locality_name() == "kernel"
    assert MarginalPDPTechnique().locality_name() == "marginal"
    assert RawDataTechnique().locality_name() is None
    assert ComparisonTechnique().locality_name() is None


def test_comparison_requires_source() -> None:
    fig, canvas = _canvas()
    try:
        with pytest.raises(ValueError):
            ComparisonTechnique().render(RenderRequest(), canvas, "matplotlib")
    finally:
        plt.close(fig)


def test_technique_unknown_backend_raises(regression_context: ExplanationContext) -> None:
    context = _single_feature_context(regression_context)
    fig, canvas = _canvas()
    try:
        with pytest.raises(ValueError):
            PDPTechnique().render(RenderRequest(source=_source(context)), canvas, "svg")
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def test_registry_resolves_builtins_and_aliases() -> None:
    registry = build_default_registry()
    assert isinstance(registry.get("PDP"), PDPTechnique)
    assert isinstance(registry.get("lpdp"), LocalPDPTechnique)
    assert isinstance(registry.get("m-PDP"), MarginalPDPTechnique)
    assert isinstance(registry.get("all"), ComparisonTechnique)


def test_registry_has_classification_techniques() -> None:
    registry = build_default_registry()
    assert registry.contains("PDP-class")
    assert registry.contains("l-PDP-class")


def test_registry_custom_registration() -> None:
    registry = build_default_registry()

    class CustomTechnique(PDPTechnique):
        pass

    registry.register("custom", CustomTechnique())
    assert isinstance(registry.get("custom"), CustomTechnique)


def test_registry_unknown_name_raises() -> None:
    registry = build_default_registry()
    with pytest.raises(KeyError):
        registry.get("does-not-exist")


def test_registry_holds_technique_instances() -> None:
    registry = build_default_registry()
    assert all(isinstance(value, Technique) for value in registry.values())


def test_feature_kind_enum_available() -> None:
    assert FeatureKind.NUMERICAL is not FeatureKind.CATEGORICAL


# ---------------------------------------------------------------------------
# ClassDistributionTechnique (class-violin / class-box)
# ---------------------------------------------------------------------------

from fgx.coring.summarizing import FeatureKind as _FeatureKind  # noqa: E402
from fgx.explaining.techniquing import ClassDistributionTechnique  # noqa: E402

_FEATURE = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_PROBS = {
    "A": np.array([0.9, 0.8, 0.85, 0.1, 0.2, 0.15, 0.3, 0.25, 0.2]),
    "B": np.array([0.05, 0.1, 0.1, 0.8, 0.7, 0.75, 0.2, 0.25, 0.3]),
    "C": np.array([0.05, 0.1, 0.05, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5]),
}


def _class_request() -> RenderRequest:
    return RenderRequest(
        classes=["A", "B", "C"],
        raw_feature=_FEATURE,
        raw_probabilities=_PROBS,
        feature_kind=_FeatureKind.CATEGORICAL,
    )


@pytest.mark.parametrize("kind", ["violin", "box"])
def test_class_distribution_renders(kind: str) -> None:
    fig, canvas = _canvas()
    ClassDistributionTechnique(kind=kind).render(_class_request(), canvas, "matplotlib")
    labels = [t.get_text() for t in canvas.ax().get_xticklabels()]
    assert labels == ["0.0", "1.0", "2.0"]
    plt.close(fig)  # type: ignore[arg-type]


def test_class_distribution_default_is_violin() -> None:
    assert ClassDistributionTechnique().default_params()["kind"] == "violin"


def test_class_distribution_requires_classification() -> None:
    fig, canvas = _canvas()
    request = RenderRequest(feature_kind=_FeatureKind.CATEGORICAL)
    with pytest.raises(ValueError):
        ClassDistributionTechnique().render(request, canvas, "matplotlib")
    plt.close(fig)  # type: ignore[arg-type]


def test_class_distribution_requires_categorical_feature() -> None:
    fig, canvas = _canvas()
    request = RenderRequest(
        classes=["A", "B", "C"],
        raw_feature=_FEATURE,
        raw_probabilities=_PROBS,
        feature_kind=_FeatureKind.NUMERICAL,
    )
    with pytest.raises(ValueError):
        ClassDistributionTechnique().render(request, canvas, "matplotlib")
    plt.close(fig)  # type: ignore[arg-type]


def test_class_distribution_bad_kind_raises() -> None:
    with pytest.raises(ValueError):
        ClassDistributionTechnique(kind="swarm")


def test_registry_has_class_distribution_techniques() -> None:
    registry = build_default_registry()
    assert registry.get("class-violin") is not None
    assert registry.get("class-box") is not None


# ---------------------------------------------------------------------------
# Feature-kind-aware categorical rendering of the class techniques
# ---------------------------------------------------------------------------

from fgx.explaining.techniquing import (  # noqa: E402
    ClassDensityTechnique,
    StackedClassificationTechnique,
)

_CAT_FEATURE = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
_CAT_CLASSES = ["A", "B"]
_CAT_PROBS = {
    "A": np.array([0.9, 0.8, 0.2, 0.3, 0.5, 0.4]),
    "B": np.array([0.1, 0.2, 0.8, 0.7, 0.5, 0.6]),
}
_CAT_LABELS = np.array(["A", "A", "B", "B", "A", "B"])


def test_stacked_classification_categorical_renders_grouped() -> None:
    fig, canvas = _canvas()
    request = RenderRequest(
        classes=_CAT_CLASSES,
        raw_feature=_CAT_FEATURE,
        raw_probabilities=_CAT_PROBS,
        feature_kind=FeatureKind.CATEGORICAL,
    )
    StackedClassificationTechnique("kernel", categorical_kind="violin").render(
        request, canvas, "matplotlib"
    )
    labels = [t.get_text() for t in canvas.ax().get_xticklabels()]
    assert labels == ["0.0", "1.0", "2.0"]
    plt.close(fig)  # type: ignore[arg-type]


def test_class_density_categorical_renders_stacked_histogram() -> None:
    fig, canvas = _canvas()
    request = RenderRequest(
        classes=_CAT_CLASSES,
        raw_x=_CAT_FEATURE,
        raw_feature=_CAT_FEATURE,
        raw_classes=_CAT_LABELS,
        feature_kind=FeatureKind.CATEGORICAL,
    )
    ClassDensityTechnique().render(request, canvas, "matplotlib")
    # stacked bars: at least one patch per category/class present.
    assert len(canvas.ax().patches) > 0
    labels = [t.get_text() for t in canvas.ax().get_xticklabels()]
    assert labels == ["0.0", "1.0", "2.0"]
    plt.close(fig)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Locality-weighted categorical rendering (CategoricalKernel)
# ---------------------------------------------------------------------------


def _island_context(smoothing: float) -> ExplanationContext:
    import pandas as pd

    from fgx.coring.configuring.basing import ClassificationBaseConfiguration
    from fgx.coring.configuring.featuring import CategoricalFeatureConfiguration
    from fgx.mathing.localiting.kerneling import Bandwidth, CategoricalKernel, GaussianKernel

    dataset = pd.DataFrame({"island": np.array([0.0, 0.0, 1.0, 1.0, 1.0, 2.0])})

    def model(frame: pd.DataFrame) -> np.ndarray:
        codes = frame["island"].to_numpy(float)
        probability = np.where(codes == 0.0, 0.9, np.where(codes == 1.0, 0.4, 0.1))
        return np.column_stack([probability, 1.0 - probability])

    kernel = CategoricalKernel(
        GaussianKernel(Bandwidth.from_value(1.0)), levels=[3], lambdas=[smoothing]
    )
    island = CategoricalFeatureConfiguration.from_default(dataset, "island")
    localities = default_localities(dataset, [island])
    localities["kernel"] = LocalityConfiguration(["island"], kernel)
    return ExplanationContext(
        ExplanationConfiguration(
            ClassificationBaseConfiguration(model=model, dataset=dataset, class_names=["A", "B"]),
            [island],
            localities,
        )
    )


def _island_source(context: ExplanationContext) -> SummarySource:
    def summary_fn(locality: str, class_selector: str | int | None) -> ExplanationSummary:
        return ExplanationSummary(context.generate(locality), "island", class_selector)

    return SummarySource(summary_fn, lambda: ["A", "B"])


def test_stacked_weighted_grouped_zero_lambda_matches_indicator() -> None:
    technique = StackedClassificationTechnique("kernel")
    _, data, weights = technique._weighted_grouped(_island_source(_island_context(0.0)), ["A"])
    # instance i keeps weight only at its own island: 2, 3 and 1 instances.
    assert [sum(1 for w in row[0] if w > 0.0) for row in weights] == [2, 3, 1]
    assert [row[0][0] for row in data] == pytest.approx([0.9, 0.4, 0.1])


def test_stacked_weighted_grouped_positive_lambda_weights_every_instance() -> None:
    technique = StackedClassificationTechnique("kernel")
    _, _, weights = technique._weighted_grouped(_island_source(_island_context(0.1)), ["A"])
    assert len(weights) == 3
    for row in weights:
        column = np.asarray(row[0])
        assert np.all(column > 0.0)
        assert column.max() / column.min() == pytest.approx(0.9 / 0.05)


def test_stacked_categorical_weighted_renders_grouped() -> None:
    context = _island_context(0.1)
    fig, canvas = _canvas()
    request = RenderRequest(
        source=_island_source(context),
        classes=["A", "B"],
        feature_kind=FeatureKind.CATEGORICAL,
    )
    StackedClassificationTechnique("kernel").render(
        request, canvas, "matplotlib", {"categorical_weighted": True}
    )
    assert len(canvas.ax().get_xticklabels()) == 3
    assert len(canvas.ax().collections) > 0
    plt.close(fig)  # type: ignore[arg-type]


def test_stacked_categorical_weighted_is_off_by_default() -> None:
    params = StackedClassificationTechnique("kernel").default_params()
    assert params["categorical_weighted"] is False


def test_stacked_categorical_weighted_default_comes_from_constructor() -> None:
    technique = StackedClassificationTechnique("kernel", categorical_weighted=True)
    assert technique.default_params()["categorical_weighted"] is True


def test_registry_l_pdp_class_follows_the_paper() -> None:
    # Paper Eq. (8): the per-class l-PDP curves stack to height 1, and the
    # categorical violins are weighted by the Aitchison-Aitken kernel (Eq. (10)).
    params = build_default_registry().get("l-PDP-class").default_params()
    assert params["scale_by_reliability"] is False
    assert params["categorical_weighted"] is True


def test_registry_pdp_class_is_unweighted_and_unscaled() -> None:
    params = build_default_registry().get("PDP-class").default_params()
    assert params["scale_by_reliability"] is False
    assert params["categorical_weighted"] is False


def test_registry_l_pdp_class_alias_shares_the_paper_defaults() -> None:
    registry = build_default_registry()
    assert registry.get("lpdp-class") is registry.get("l-PDP-class")


def test_stacked_categorical_weighted_override_still_wins() -> None:
    technique = StackedClassificationTechnique("kernel", categorical_weighted=True)
    style = {**technique.default_params(), "categorical_weighted": False}
    assert style["categorical_weighted"] is False


def test_stacked_categorical_unweighted_requires_raw_probabilities() -> None:
    fig, canvas = _canvas()
    request = RenderRequest(
        source=_island_source(_island_context(0.1)),
        classes=["A", "B"],
        feature_kind=FeatureKind.CATEGORICAL,
    )
    with pytest.raises(ValueError):
        StackedClassificationTechnique("kernel").render(request, canvas, "matplotlib")
    plt.close(fig)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Positions, categories and markers
# ---------------------------------------------------------------------------

import pandas as pd  # noqa: E402

from fgx.coring.configuring.basing import (  # noqa: E402
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import CategoricalFeatureConfiguration  # noqa: E402
from fgx.explaining.techniquing._shared import (  # noqa: E402
    feature_positions,
    grouped_class_probabilities,
    render_markers,
    resolve_categories,
    single_point_segments,
)
from fgx.visualizing import Color  # noqa: E402


def _context_of(
    dataset: pd.DataFrame,
    configuration: object,
    model: object,
    classes: list[str] | None = None,
    **locality_options: object,
) -> ExplanationContext:
    """Return a context with the default localities; ``locality_options`` shape them."""
    if classes is None:
        base = RegressionBaseConfiguration(model=model, dataset=dataset)  # type: ignore[arg-type]
    else:
        base = ClassificationBaseConfiguration(model=model, dataset=dataset, class_names=classes)  # type: ignore[arg-type]
    localities = default_localities(dataset, [configuration], **locality_options)  # type: ignore[list-item, arg-type]
    return ExplanationContext(ExplanationConfiguration(base, [configuration], localities))  # type: ignore[list-item]


def _month_context() -> ExplanationContext:
    months = np.tile(np.arange(1.0, 13.0), 5)
    dataset = pd.DataFrame({"mnth": months, "t": np.linspace(0.0, 1.0, months.size)})
    configuration = NumericalFeatureConfiguration("mnth", np.arange(1.0, 13.0))
    return _context_of(
        dataset, configuration, lambda frame: frame["mnth"].to_numpy(float), periods={"mnth": 12}
    )


def _island_regression_context() -> ExplanationContext:
    dataset = pd.DataFrame({"island": ["c", "a", "b", "a", "c", "a"], "t": np.arange(6.0)})
    configuration = CategoricalFeatureConfiguration.from_default(dataset, "island")
    values = {"a": 1.0, "b": 2.0, "c": 4.0}
    return _context_of(
        dataset,
        configuration,
        lambda frame: np.array([values[v] for v in frame["island"]]) + frame["t"].to_numpy(float),
    )


def _summary_source(context: ExplanationContext, feature: str) -> SummarySource:
    kind = (
        FeatureKind.CATEGORICAL
        if isinstance(
            context.configuration.feature_configurations[0], CategoricalFeatureConfiguration
        )
        else FeatureKind.NUMERICAL
    )

    def summary_fn(locality: str, class_selector: str | int | None) -> ExplanationSummary:
        return ExplanationSummary(context.generate(locality), feature, class_selector, kind)

    return SummarySource(summary_fn, list)


def test_feature_positions_numerical_and_categorical() -> None:
    months = _summary_source(_month_context(), "mnth").summary("uniform")
    np.testing.assert_array_equal(feature_positions(months), np.arange(1.0, 13.0))
    islands = _summary_source(_island_regression_context(), "island").summary("uniform")
    np.testing.assert_array_equal(feature_positions(islands), [0.0, 1.0, 2.0])


def test_feature_positions_single_value_and_string_values() -> None:
    dataset = pd.DataFrame({"g": ["only"] * 3, "t": np.arange(3.0)})
    context = _context_of(
        dataset,
        CategoricalFeatureConfiguration.from_default(dataset, "g"),
        lambda frame: frame["t"].to_numpy(float),
    )
    summary = _summary_source(context, "g").summary("uniform")
    np.testing.assert_array_equal(feature_positions(summary), [0.0])


def test_feature_positions_rejects_non_numeric_numerical_summary() -> None:
    dataset = pd.DataFrame({"g": ["a", "b"], "t": [0.0, 1.0]})
    context = _context_of(
        dataset,
        CategoricalFeatureConfiguration.from_default(dataset, "g"),
        lambda frame: frame["t"].to_numpy(float),
    )
    summary = ExplanationSummary(context.generate("uniform"), "g", None, FeatureKind.NUMERICAL)
    with pytest.raises(ValueError):
        feature_positions(summary)


def test_resolve_categories() -> None:
    assert resolve_categories(["z", "a"], ["a", "z", "a"]) == ["z", "a"]
    assert resolve_categories(None, np.array([2.0, 1.0, 2.0])) == [1.0, 2.0]
    assert resolve_categories(None, []) == []
    assert resolve_categories([], ["a"]) == []


def test_grouped_class_probabilities_follows_given_categories() -> None:
    feature = np.array(["b", "a", "b", "zz"])
    probabilities = {"A": np.array([0.1, 0.2, 0.3, 0.4]), "B": np.array([0.9, 0.8, 0.7, 0.6])}
    labels, data = grouped_class_probabilities(feature, probabilities, ["A", "B"], ["b", "a"])
    assert labels == ["b", "a"]
    assert data == [[[0.1, 0.3], [0.9, 0.7]], [[0.2], [0.8]]]  # "zz" is not a category
    labels, _ = grouped_class_probabilities(feature, probabilities, ["A"])
    assert labels == ["a", "b", "zz"]
    with pytest.raises(KeyError):
        grouped_class_probabilities(feature, probabilities, ["C"])


def test_single_point_segments() -> None:
    xs, ys = single_point_segments([([0.0, 1.0], [1.0, 1.0]), ([2.0], [5.0]), ([3.0], [np.nan])])
    np.testing.assert_array_equal(xs, [2.0, 3.0])
    assert ys[0] == 5.0 and np.isnan(ys[1])
    xs, _ = single_point_segments([([0.0, 1.0], [0.0, 1.0])])
    assert xs.size == 0
    assert single_point_segments([])[0].size == 0


def test_render_markers_draws_finite_points_only() -> None:
    fig, canvas = _canvas()
    style = {"marker_size": 20.0}
    render_markers(
        np.array([0.0, 1.0, 2.0]),
        np.array([1.0, np.nan, 3.0]),
        Color.from_name("navy"),
        style,
        canvas,
        "matplotlib",
    )
    offsets = canvas.ax().collections[0].get_offsets()
    np.testing.assert_array_equal(np.asarray(offsets), [[0.0, 1.0], [2.0, 3.0]])
    render_markers(
        np.array([0.0]), np.array([np.nan]), Color.from_name("navy"), style, canvas, "matplotlib"
    )
    assert len(canvas.ax().collections) == 1  # nothing drawn without finite points
    with pytest.raises(ValueError):
        render_markers(
            np.array([0.0]), np.array([1.0]), Color.from_name("navy"), style, canvas, "svg"
        )
    plt.close(fig)  # type: ignore[arg-type]


def test_width_mode_l_ice_is_one_bundle_split_into_contiguous_runs() -> None:
    fig, canvas = _canvas()
    source = _summary_source(_month_context(), "mnth")
    LocalPDPTechnique().render(
        RenderRequest(source=source), canvas, "matplotlib", {"ice_threshold": 0.3}
    )
    # One LineCollection for every l-ICE line plus the reliability-width mean.
    assert len(canvas.ax().collections) == 2
    ice = canvas.ax().collections[0]
    jumps = [abs(segment[1][0] - segment[0][0]) for segment in ice.get_segments()]
    assert jumps and max(jumps) == pytest.approx(1.0)  # never across clipped months
    widths = np.asarray(ice.get_linewidths(), dtype=float)
    assert widths.min() >= 0.2 and widths.max() <= 2.7
    plt.close(fig)  # type: ignore[arg-type]


def test_width_mode_l_ice_draws_nothing_when_every_weight_is_clipped() -> None:
    fig, canvas = _canvas()
    source = _summary_source(_month_context(), "mnth")
    LocalPDPTechnique().render(
        RenderRequest(source=source), canvas, "matplotlib", {"ice_threshold": 2.0}
    )
    assert len(canvas.ax().collections) == 1  # only the mean line
    plt.close(fig)  # type: ignore[arg-type]


def test_categorical_expectation_draws_mean_markers_at_positions() -> None:
    fig, canvas = _canvas()
    source = _summary_source(_island_regression_context(), "island")
    PDPTechnique().render(
        RenderRequest(source=source, feature_kind=FeatureKind.CATEGORICAL), canvas, "matplotlib"
    )
    markers = canvas.ax().collections[-1]
    np.testing.assert_array_equal(np.asarray(markers.get_offsets())[:, 0], [0.0, 1.0, 2.0])
    plt.close(fig)  # type: ignore[arg-type]


def test_categorical_markers_can_be_disabled() -> None:
    fig, canvas = _canvas()
    source = _summary_source(_island_regression_context(), "island")
    PDPTechnique().render(
        RenderRequest(source=source), canvas, "matplotlib", {"categorical_markers": False}
    )
    scatters = [c for c in canvas.ax().collections if not hasattr(c, "get_segments")]
    assert not scatters
    assert len(canvas.ax().lines) == 1  # the PDP mean
    plt.close(fig)  # type: ignore[arg-type]


def test_categorical_m_pdp_and_comparison_mark_every_category() -> None:
    source = _summary_source(_island_regression_context(), "island")
    for technique in (MarginalPDPTechnique(), ComparisonTechnique()):
        fig, canvas = _canvas()
        technique.render(RenderRequest(source=source), canvas, "matplotlib", {"show_points": False})
        offsets = [
            np.asarray(collection.get_offsets())
            for collection in canvas.ax().collections
            if not hasattr(collection, "get_segments")
        ]
        assert any(points.shape[0] == 3 for points in offsets)
        plt.close(fig)  # type: ignore[arg-type]


def test_single_point_m_pdp_bins_are_marked(regression_context: ExplanationContext) -> None:
    # The fixture's coarse 8-point grid leaves some m-PDP bins with one grid point.
    context = _single_feature_context(regression_context)
    fig, canvas = _canvas()
    MarginalPDPTechnique().render(RenderRequest(source=_source(context)), canvas, "matplotlib")
    from fgx.explaining.techniquing._shared import bin_segments

    singles, _ = single_point_segments(bin_segments(_source(context).summary("marginal")))
    markers = [
        np.asarray(collection.get_offsets())
        for collection in canvas.ax().collections
        if not hasattr(collection, "get_segments")
    ]
    assert singles.size == 6  # 6 of the 7 bins hold a single grid point
    assert len(markers) == 1
    np.testing.assert_allclose(markers[0][:, 0], singles)
    plt.close(fig)  # type: ignore[arg-type]


def test_l_pdp_mean_has_no_single_point_markers(regression_context: ExplanationContext) -> None:
    context = _single_feature_context(regression_context)
    fig, canvas = _canvas()
    LocalPDPTechnique().render(RenderRequest(source=_source(context)), canvas, "matplotlib")
    assert all(hasattr(c, "get_segments") for c in canvas.ax().collections)
    plt.close(fig)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Classification: legends, NaN boundaries, category order
# ---------------------------------------------------------------------------


def _gap_classification_context() -> ExplanationContext:
    x1 = np.concatenate([np.linspace(0.0, 1.0, 20), np.linspace(4.0, 5.0, 20)])
    dataset = pd.DataFrame({"x1": x1, "x2": np.tile(np.linspace(-1.0, 1.0, 20), 2)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-(frame["x1"].to_numpy(float) - 2.5 + frame["x2"].to_numpy(float))))
        return np.column_stack([p, 1.0 - p])

    from fgx.mathing.localiting.kerneling import Bandwidth, EpanechnikovKernel

    configuration = NumericalFeatureConfiguration.from_default(dataset, "x1", n_points=51)
    localities = default_localities(dataset, [configuration])
    kernel = EpanechnikovKernel(Bandwidth.from_value(0.09))
    localities["kernel"] = LocalityConfiguration(["x1"], kernel)
    base = ClassificationBaseConfiguration(model=model, dataset=dataset, class_names=["pos", "neg"])
    return ExplanationContext(ExplanationConfiguration(base, [configuration], localities))


def _class_source(context: ExplanationContext) -> SummarySource:
    def summary_fn(locality: str, class_selector: str | int | None) -> ExplanationSummary:
        return ExplanationSummary(context.generate(locality), "x1", class_selector)

    return SummarySource(summary_fn, lambda: ["pos", "neg"])


def test_stacked_areas_are_labelled_with_the_classes() -> None:
    fig, canvas = _canvas()
    StackedClassificationTechnique("uniform").render(
        RenderRequest(source=_class_source(_gap_classification_context())), canvas, "matplotlib"
    )
    _, labels = canvas.ax().get_legend_handles_labels()
    assert labels == ["pos", "neg"]
    assert canvas.ax().get_legend() is None  # labelled, but no legend drawn per cell
    plt.close(fig)  # type: ignore[arg-type]


@pytest.mark.plotly
def test_stacked_areas_plotly_legend_entries() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    from fgx.visualizing.elementing.canvasing import PlotlyCanvas

    canvas = PlotlyCanvas(go.Figure())
    StackedClassificationTechnique("kernel").render(
        RenderRequest(source=_class_source(_gap_classification_context())), canvas, "plotly"
    )
    assert [trace.name for trace in canvas.fig().data if trace.showlegend] == ["pos", "neg"]


def test_boundary_std_lines_have_gaps_where_unsupported() -> None:
    fig, canvas = _canvas()
    StackedClassificationTechnique("kernel").render(
        RenderRequest(source=_class_source(_gap_classification_context())),
        canvas,
        "matplotlib",
        {"show_boundary_std": True, "scale_by_reliability": False},
    )
    lines = canvas.ax().lines
    assert len(lines) == 2
    for line in lines:
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        assert np.isnan(y[(x > 2.0) & (x < 3.0)]).all()
        assert np.isfinite(y[x < 0.5]).all()
    plt.close(fig)  # type: ignore[arg-type]


def test_class_distribution_uses_request_categories() -> None:
    fig, canvas = _canvas()
    request = _class_request()
    request.categories = [2.0, 0.0, 1.0]
    ClassDistributionTechnique().render(request, canvas, "matplotlib")
    assert [t.get_text() for t in canvas.ax().get_xticklabels()] == ["2.0", "0.0", "1.0"]
    plt.close(fig)  # type: ignore[arg-type]


def test_class_density_categorical_uses_request_categories() -> None:
    fig, canvas = _canvas()
    request = RenderRequest(
        classes=_CAT_CLASSES,
        raw_x=_CAT_FEATURE,
        raw_feature=_CAT_FEATURE,
        raw_classes=_CAT_LABELS,
        feature_kind=FeatureKind.CATEGORICAL,
        categories=[2.0, 1.0, 0.0, 9.0],
    )
    ClassDensityTechnique().render(request, canvas, "matplotlib")
    assert [t.get_text() for t in canvas.ax().get_xticklabels()] == ["2.0", "1.0", "0.0", "9.0"]
    plt.close(fig)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Techniques that draw one class, and models with fewer than two classes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["PDP", "l-PDP", "l-PDP-std", "m-PDP", "all", "lpdp", "raw"])
def test_line_and_raw_techniques_draw_one_class(name: str) -> None:
    assert build_default_registry().get(name).draws_one_class() is True


@pytest.mark.parametrize(
    "name", ["PDP-class", "l-PDP-class", "class-dist", "class-violin", "class-box"]
)
def test_class_techniques_do_not_draw_one_class(name: str) -> None:
    assert build_default_registry().get(name).draws_one_class() is False


def test_custom_technique_draws_one_class_only_when_it_says_so_edge_case() -> None:
    class Custom(Technique):
        def locality_name(self) -> str | None:
            return None

        def default_params(self) -> dict[str, object]:
            return {}

        def render(self, request, canvas, backend, params=None) -> None:  # type: ignore[no-untyped-def]
            return None

    class CustomPDP(PDPTechnique):
        pass

    assert Custom().draws_one_class() is False
    assert CustomPDP().draws_one_class() is True


def _regression_source() -> SummarySource:
    def summary_fn(locality: str, class_selector: str | int | None) -> ExplanationSummary:
        raise AssertionError("a regression source has no class summary")

    return SummarySource(summary_fn, list)


@pytest.mark.parametrize(
    ("technique", "request_"),
    [
        (StackedClassificationTechnique("uniform"), RenderRequest(source=_regression_source())),
        (
            StackedClassificationTechnique("kernel"),
            RenderRequest(feature_kind=FeatureKind.CATEGORICAL),
        ),
        (ClassDistributionTechnique(), RenderRequest(feature_kind=FeatureKind.CATEGORICAL)),
        (ClassDensityTechnique(), RenderRequest(raw_x=np.zeros(3))),
    ],
)
def test_class_techniques_need_at_least_two_classes(
    technique: Technique, request_: RenderRequest
) -> None:
    fig, canvas = _canvas()
    try:
        with pytest.raises(ValueError, match=r"at least two classes \(one probability column"):
            technique.render(request_, canvas, "matplotlib")
    finally:
        plt.close(fig)  # type: ignore[arg-type]
