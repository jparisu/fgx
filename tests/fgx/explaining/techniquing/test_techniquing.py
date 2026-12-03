"""Unit tests for techniques and the technique registry."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ConfigurationContext  # noqa: E402
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402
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
    base = regression_context.configuration_context.base_configuration
    single = ConfigurationContext(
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
