"""Unit tests for the ExplanationGridPlot facade."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring.featuring import FeatureConfiguration
from fgx.explaining import ExplanationGridPlot
from fgx.explaining._shared import feature_kind
from fgx.explaining.layering._shared import explanation_summary, raw_data


def _plot(
    source: ExplanationContext | Mapping[str, ExplanationContext],
    features: str | int | Sequence[str | int],
    **options: Any,
) -> ExplanationGridPlot:
    """Return ``ExplanationGridPlot.from_default`` on the base configuration of ``source``.

    A feature that ``source`` studies keeps the source's configuration (its
    grid), so the fixtures choose the grids of the plotted features.
    """
    contexts = dict(source) if isinstance(source, Mapping) else {"dataset": source}
    first = next(iter(contexts.values()))
    configured = {
        configuration.study_feature: configuration
        for configuration in first.configuration.feature_configurations
    }
    names = [features] if isinstance(features, (str, int)) else list(features)
    entries: list[str | FeatureConfiguration] = [
        configured.get(str(name), str(name)) for name in names
    ]
    bases = {label: context.configuration.base_configuration for label, context in contexts.items()}
    base = bases if isinstance(source, Mapping) else bases["dataset"]
    return ExplanationGridPlot.from_default(base, entries, **options)


def test_defaults_build_technique_rows_single_feature_column(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(regression_context, features="x1").render()
    panel = plot.panel()
    # default techniques => 3 rows; single feature => 1 column; distribution on.
    assert panel.cell(0, 0) is not None
    assert panel.cell(2, 0) is not None
    assert panel.distribution_cell(0) is not None


def test_multi_feature_columns(regression_context: ExplanationContext) -> None:
    plot = _plot(regression_context, features=["x1", "x2"], techniques=["PDP", "l-PDP"]).render()
    panel = plot.panel()
    assert panel.cell(1, 1) is not None


def test_swapped_binding_features_on_rows(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP", "l-PDP"],
        rows="feature",
        cols="technique",
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_distribution_can_be_disabled(regression_context: ExplanationContext) -> None:
    plot = _plot(regression_context, features="x1", techniques=["PDP"], distribution=False).render()
    assert plot.panel().distribution_cell(0) is None


@pytest.mark.plotly
def test_plotly_backend_renders(regression_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    plot = _plot(regression_context, features="x1", techniques=["PDP", "l-PDP"]).render("plotly")
    assert len(plot.panel().figure_panel().fig().data) > 0


def test_classification_class_selector(classification_context: ExplanationContext) -> None:
    plot = _plot(
        classification_context,
        features="x1",
        techniques=["PDP"],
        class_selector="class_1",
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_comparison_technique_cell(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=[[("raw", {"size": 12.0}), "PDP", "m-PDP", "l-PDP"]],
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_stacked_classification_techniques(classification_context: ExplanationContext) -> None:
    plot = _plot(
        classification_context,
        features="x1",
        techniques=["raw", "PDP-class", "l-PDP-class"],
    ).render()
    assert plot.panel().cell(2, 0) is not None


def test_distribution_pdf_option(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context, features="x1", techniques=["l-PDP"], distribution_pdf=True
    ).render()
    assert plot.panel().distribution_cell(0) is not None


def test_width_height_and_class_density(classification_context: ExplanationContext) -> None:
    plot = _plot(
        classification_context,
        features="x1",
        techniques=["class-dist", "PDP-class"],
        width=8.0,
        height=6.0,
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_axis_font_size_applies_to_every_cell(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context, features=["x1", "x2"], techniques=["PDP"], axis_font_size=18.0
    ).render()
    panel = plot.panel()
    for canvas in (panel.cell(0, 0), panel.cell(0, 1), panel.distribution_cell(1)):
        axes = canvas.ax()  # type: ignore[union-attr]
        assert axes.xaxis.label.get_fontsize() == 18.0
        assert axes.yaxis.label.get_fontsize() == 18.0
        assert all(tick.get_fontsize() == 18.0 for tick in axes.get_yticklabels())


def test_legend_font_size_applies_to_technique_legends(
    classification_context: ExplanationContext,
) -> None:
    plot = _plot(
        classification_context, features="x1", techniques=["class-dist"], legend_font_size=14.0
    ).render()
    legend = plot.panel().cell(0, 0).ax().get_legend()  # type: ignore[union-attr]
    assert legend is not None
    assert all(text.get_fontsize() == 14.0 for text in legend.get_texts())


@pytest.mark.plotly
def test_axis_font_size_plotly_backend(regression_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        axis_font_size=12.0,
        legend_font_size=13.0,
    ).render("plotly")
    layout = plot.panel().figure_panel().fig().layout
    assert layout.xaxis.tickfont.size == 12.0
    assert layout.yaxis.title.font.size == 12.0
    assert layout.legend.font.size == 13.0


def test_font_sizes_default_keep_technique_legend_size(
    classification_context: ExplanationContext,
) -> None:
    import matplotlib as mpl

    plot = _plot(classification_context, features="x1", techniques=["class-dist"])
    legend = plot.render().panel().cell(0, 0).ax().get_legend()  # type: ignore[union-attr]
    x_small = mpl.font_manager.FontProperties(size="x-small").get_size()
    assert all(text.get_fontsize() == x_small for text in legend.get_texts())


@pytest.mark.parametrize("name", ["axis_font_size", "legend_font_size"])
@pytest.mark.parametrize("size", [0.0, -3.0])
def test_non_positive_font_size_raises(
    regression_context: ExplanationContext, name: str, size: float
) -> None:
    with pytest.raises(ValueError, match=name):
        _plot(regression_context, features="x1", **{name: size})


def test_axis_labels_replace_feature_and_technique_names(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP", "l-PDP-std"],
        axis_labels={"x1": "$x_1$", "l-PDP-std": "l-PDP ± std"},
    ).render()
    panel = plot.panel()
    assert panel.distribution_cell(0).ax().get_xlabel() == "$x_1$"  # type: ignore[union-attr]
    assert panel.distribution_cell(1).ax().get_xlabel() == "x2"  # type: ignore[union-attr]
    assert panel.cell(0, 0).ax().get_ylabel() == "PDP"  # type: ignore[union-attr]
    assert panel.cell(1, 0).ax().get_ylabel() == "l-PDP ± std"  # type: ignore[union-attr]


@pytest.mark.plotly
def test_axis_labels_plotly_backend(regression_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        axis_labels={"x1": "$x_1$", "PDP": "partial dependence"},
    ).render("plotly")
    layout = plot.panel().figure_panel().fig().layout
    assert layout.xaxis2.title.text == "$x_1$"  # bottom (distribution) row
    assert layout.yaxis.title.text == "partial dependence"


def test_axis_labels_unknown_names_are_ignored(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        axis_labels={"not-a-feature": "unused", "bikes": "unused"},
    ).render()
    assert plot.panel().distribution_cell(0).ax().get_xlabel() == "x1"  # type: ignore[union-attr]


def test_axis_labels_non_string_text_raises(regression_context: ExplanationContext) -> None:
    with pytest.raises(TypeError, match="axis_labels"):
        _plot(regression_context, features="x1", axis_labels={"x1": 1})  # type: ignore[dict-item]


def test_axis_labels_texttt_becomes_mathtext_and_draws(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["l-PDP-std"],
        axis_labels={"x1": r"Feature \texttt{bill\_length mm}", "l-PDP-std": r"\texttt{l-PDP}"},
    ).render()
    panel = plot.panel()
    xlabel = panel.distribution_cell(0).ax().get_xlabel()  # type: ignore[union-attr]
    assert xlabel == r"Feature $\mathtt{bill\_length\ mm}$"
    assert panel.cell(0, 0).ax().get_ylabel() == r"$\mathtt{l\text{-}PDP}$"  # type: ignore[union-attr]
    panel.cell(0, 0).ax().get_figure().canvas.draw()  # type: ignore[union-attr]  # mathtext parses


def test_text_font_commands_inside_math_and_in_ticks(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        axis_labels={"x1": r"$\textbf{x}_1 + \textit{a}$"},
        feature_ticks={"x1": {0: r"\texttt{low_x}", 5: r"\textsf{high}"}},
    ).render()
    axes = plot.panel().distribution_cell(0).ax()  # type: ignore[union-attr]
    assert axes.get_xlabel() == r"$\mathbf{x}_1 + \mathit{a}$"
    texts = [tick.get_text() for tick in axes.get_xticklabels()]
    assert texts == [r"$\mathtt{low\_x}$", r"$\mathsf{high}$"]
    axes.get_figure().canvas.draw()


def test_text_font_commands_edge_cases_keep_text(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP"],
        # an odd number of $ is plain text for matplotlib; no command -> untouched
        axis_labels={"x1": r"cost in $ \texttt{x}", "x2": "plain_name"},
    ).render()
    panel = plot.panel()
    assert panel.distribution_cell(0).ax().get_xlabel() == r"cost in $ \texttt{x}"  # type: ignore[union-attr]
    assert panel.distribution_cell(1).ax().get_xlabel() == "plain_name"  # type: ignore[union-attr]


@pytest.mark.parametrize("text", [r"\texttt{unclosed", r"\textbf{nested {braces}}"])
def test_unclosed_text_font_command_raises(
    regression_context: ExplanationContext, text: str
) -> None:
    with pytest.raises(ValueError, match="text-font command"):
        _plot(regression_context, features="x1", axis_labels={"x1": text})


def test_feature_ticks_set_every_cell_of_the_column(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP", "l-PDP"],
        feature_ticks={"x1": {0: "low", 2.5: "mid", 5: "high"}},
    ).render()
    panel = plot.panel()
    for canvas in (panel.cell(0, 0), panel.cell(1, 0), panel.distribution_cell(0)):
        assert list(canvas.ax().get_xticks()) == [0.0, 2.5, 5.0]  # type: ignore[union-attr]
    # Inner cells hide their tick texts; the bottom (distribution) cell shows them.
    bottom_ticks = panel.distribution_cell(0).ax().get_xticklabels()  # type: ignore[union-attr]
    assert [tick.get_text() for tick in bottom_ticks] == ["low", "mid", "high"]
    x2_ticks = panel.distribution_cell(1).ax().get_xticklabels()  # type: ignore[union-attr]
    assert [tick.get_text() for tick in x2_ticks] != ["low", "mid", "high"]


def test_feature_ticks_replace_categorical_technique_ticks() -> None:
    names = {0: "Biscoe", 1: "Dream", 2: "Torgersen"}
    plot = _plot(
        _categorical_classification_context(),
        features="island",
        techniques=["class-violin"],
        categorical_features=["island"],
        distribution=False,
        feature_ticks={"island": names},
    ).render()
    axes = plot.panel().cell(0, 0).ax()  # type: ignore[union-attr]
    assert [tick.get_text() for tick in axes.get_xticklabels()] == list(names.values())


def test_feature_ticks_unknown_feature_is_ignored(
    regression_context: ExplanationContext,
) -> None:
    matplotlib_plot = _plot(
        regression_context, features="x1", techniques=["PDP"], feature_ticks={"mnth": {1: "Jan"}}
    ).render()
    labels = matplotlib_plot.panel().distribution_cell(0).ax().get_xticklabels()  # type: ignore[union-attr]
    assert "Jan" not in [tick.get_text() for tick in labels]


@pytest.mark.plotly
def test_feature_ticks_plotly_backend(regression_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    plotly_plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP"],
        feature_ticks={"x1": {0: "low", 5: "high"}},
    ).render("plotly")
    layout = plotly_plot.panel().figure_panel().fig().layout
    # x1's column (main cell and distribution cell) carries the ticks; x2 keeps its own.
    assert layout.xaxis.tickvals == (0.0, 5.0)
    assert layout.xaxis3.ticktext == ("low", "high")
    assert layout.xaxis2.ticktext is None


@pytest.mark.parametrize(
    "ticks",
    [
        {"x1": [0, 1]},  # not a mapping
        {"x1": {"0": "zero"}},  # position is not a number
        {"x1": {True: "yes"}},  # booleans are not positions
        {"x1": {0: 1}},  # text is not a string
    ],
)
def test_feature_ticks_invalid_entries_raise(
    regression_context: ExplanationContext, ticks: dict[str, object]
) -> None:
    with pytest.raises(TypeError, match="feature_ticks"):
        _plot(regression_context, features="x1", feature_ticks=ticks)  # type: ignore[arg-type]


def test_plain_stacked_with_reliability_line(classification_context: ExplanationContext) -> None:
    plot = _plot(
        classification_context,
        features="x1",
        techniques=[("l-PDP-class", {"scale_by_reliability": False})],
        distribution_reliability=True,
    ).render()
    assert plot.panel().distribution_cell(0) is not None


def test_distribution_shared_y_equalizes_ranges(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP"],
        distribution_shared_y=True,
    ).render()
    panel = plot.panel()
    top0 = panel.distribution_cell(0).ax().get_ylim()  # type: ignore[union-attr]
    top1 = panel.distribution_cell(1).ax().get_ylim()  # type: ignore[union-attr]
    assert top0 == top1


def test_distribution_y_is_shared_by_default_and_can_be_split() -> None:
    def tops(shared: bool | None) -> list[float]:
        options: dict[str, Any] = {"distribution_relative": False}
        if shared is not None:
            options["distribution_shared_y"] = shared
        plot = _plot(
            _month_context(), features=["mnth", "temp"], techniques=["PDP"], **options
        ).render()
        panel = plot.panel()
        return [panel.distribution_cell(col).ax().get_ylim()[1] for col in (0, 1)]  # type: ignore[union-attr]

    default, split = tops(None), tops(False)
    assert default[0] == default[1]
    assert split[0] != split[1]


def test_distribution_relative_puts_every_column_on_zero_to_one() -> None:
    plot = _plot(
        _month_context(),
        features=["mnth", "temp"],
        techniques=["PDP"],
        distribution_pdf=True,
        distribution_relative=True,
    ).render()
    panel = plot.panel()
    for col in (0, 1):
        ax = panel.distribution_cell(col).ax()  # type: ignore[union-attr]
        tallest = max(
            [patch.get_height() for patch in ax.patches]
            + [float(_np.max(line.get_ydata())) for line in ax.lines]
        )
        assert tallest == pytest.approx(1.0)
        assert ax.get_ylim()[0] == 0.0 and ax.get_ylim()[1] == pytest.approx(1.0 / 0.95)


def test_distribution_fade_outside_reaches_the_distribution_layer() -> None:
    def dashed(fade: bool) -> int:
        plot = _plot(
            _month_context(), features="mnth", techniques=["PDP"], distribution_fade_outside=fade
        ).render()
        ax = plot.panel().distribution_cell(0).ax()  # type: ignore[union-attr]
        return sum(patch.get_linestyle() != "solid" for patch in ax.patches)

    assert dashed(True) == 2
    assert dashed(False) == 0


def test_top_space_factor_controls_headroom(regression_context: ExplanationContext) -> None:
    tight = _plot(
        regression_context, features="x1", techniques=["PDP"], top_space_factor=0.05
    ).render()
    loose = _plot(
        regression_context, features="x1", techniques=["PDP"], top_space_factor=0.5
    ).render()
    tight_ax = tight.panel().distribution_cell(0).ax()  # type: ignore[union-attr]
    loose_ax = loose.panel().distribution_cell(0).ax()  # type: ignore[union-attr]
    tallest = max(patch.get_height() for patch in tight_ax.patches)
    # 5% headroom -> the tallest bar fills 95% of the cell; more headroom raises the top.
    assert tallest / tight_ax.get_ylim()[1] == pytest.approx(0.95, abs=0.02)
    assert loose_ax.get_ylim()[1] > tight_ax.get_ylim()[1]


def test_localities_override_is_used(regression_context: ExplanationContext) -> None:
    import numpy as np

    from fgx.mathing.localiting.marginalizing import MarginalLocality

    # A fixed 3-bin marginal over the studied feature overrides the per-dataset default.
    custom = MarginalLocality([np.linspace(0.0, 6.0, 4)], dimension_independence="multiplication")
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["m-PDP"],
        localities={"marginal": custom},
    ).render()
    used = plot._context("dataset", "x1").configuration.locality("marginal").locality
    assert used is custom


def test_feature_bins_override(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context, features="x1", techniques=["PDP"], feature_bins={"x1": 5}
    ).render()
    assert plot.panel().distribution_cell(0) is not None


def test_categorical_feature_forces_categorical_kind(
    regression_context: ExplanationContext,
) -> None:
    plot = ExplanationGridPlot.from_default(
        regression_context.configuration.base_configuration,
        "x1",
        techniques=["PDP"],
        categorical_features=["x1"],
        distribution_reliability=True,
    )
    # x1 is numeric but declared categorical, so it studies its categories.
    from fgx.explaining.summarizing import FeatureKind

    assert feature_kind(plot._context("dataset", "x1")) is FeatureKind.CATEGORICAL
    plot.render()
    assert plot.panel().distribution_cell(0) is not None


def test_segmented_marginal_mean_renders(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context, features="x1", techniques=["m-PDP"], distribution=False
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_technique_params_override(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=[("PDP", {"color": "crimson"})],
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_unbound_varying_dimension_raises(regression_context: ExplanationContext) -> None:
    # both technique and feature vary, but cols is bound to technique and rows to
    # technique's default? Bind both to same axis leaves feature unbound & varying.
    with pytest.raises(ValueError):
        _plot(
            regression_context,
            features=["x1", "x2"],
            techniques=["PDP", "l-PDP"],
            cols="technique",
        ).render()


def test_unknown_backend_raises(regression_context: ExplanationContext) -> None:
    with pytest.raises(ValueError):
        _plot(regression_context, features="x1").render("svg")


def _single_context(
    source: ExplanationContext, feature: str, **localities: Any
) -> ExplanationContext:
    """Return a context of ``source``'s model that studies only ``feature`` (8 bins)."""
    from fgx.coring.configuring import ExplanationConfiguration
    from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

    base = source.configuration.base_configuration
    configuration = NumericalFeatureConfiguration.from_default(base.dataset, feature, n_bins=8)
    return ExplanationContext(
        ExplanationConfiguration(base, [configuration], localities.get("localities"))
    )


def test_constructor_takes_one_context_per_feature_in_order(
    regression_context: ExplanationContext,
) -> None:
    x1 = _single_context(regression_context, "x1")
    x2 = _single_context(regression_context, "x2")

    plot = ExplanationGridPlot([x2, x1], techniques=["PDP", "l-PDP"]).render()

    assert plot._features == ["x2", "x1"]
    assert plot._context("dataset", "x1") is x1
    assert plot.panel().distribution_cell(1) is not None


def test_constructor_takes_contexts_by_dataset(regression_context: ExplanationContext) -> None:
    first = _single_context(regression_context, "x1")
    second = _single_context(regression_context, "x1")

    plot = ExplanationGridPlot({"a": first, "b": [second]}, techniques=["PDP"], cols="dataset")

    assert plot._dataset_labels == ["a", "b"]
    assert plot._context("b", "x1") is second
    assert plot.render().panel().cell(0, 1) is not None


def test_constructor_reuses_the_context_and_its_cached_predictions_edge_case(
    regression_context: ExplanationContext,
) -> None:
    calls: list[int] = []
    base = regression_context.configuration.base_configuration
    model = base.model

    def counting_model(frame: Any) -> Any:
        calls.append(len(frame))
        return model(frame)

    base.model = counting_model  # type: ignore[method-assign]
    single = _single_context(regression_context, "x1")
    single.predictions()

    ExplanationGridPlot(single, techniques=["PDP", "l-PDP", "m-PDP"], distribution=False).render()

    virtual_rows = 8 * len(base.dataset)
    assert calls.count(virtual_rows) == 1


@pytest.mark.parametrize(
    ("contexts", "error", "match"),
    [
        ("not a context", TypeError, "ExplanationContext"),
        ([], ValueError, "no context"),
        ({}, ValueError, "empty"),
        (["not a context"], TypeError, "ExplanationContext"),
    ],
)
def test_constructor_rejects_invalid_contexts(
    contexts: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        ExplanationGridPlot(contexts)  # type: ignore[arg-type]


def test_constructor_rejects_contexts_that_do_not_study_one_feature(
    regression_context: ExplanationContext,
) -> None:
    x1 = _single_context(regression_context, "x1")
    x2 = _single_context(regression_context, "x2")

    with pytest.raises(ValueError, match="exactly one feature"):
        ExplanationGridPlot(regression_context)
    with pytest.raises(ValueError, match="twice"):
        ExplanationGridPlot([x1, _single_context(regression_context, "x1")])
    with pytest.raises(ValueError, match="same features"):
        ExplanationGridPlot({"a": [x1], "b": [x2]}, cols="dataset")


def _categorical_classification_context() -> ExplanationContext:
    import numpy as np
    import pandas as pd

    from fgx.coring.configuring import ExplanationConfiguration
    from fgx.coring.configuring.basing import ClassificationBaseConfiguration
    from fgx.coring.configuring.featuring import CategoricalFeatureConfiguration

    rng = np.random.default_rng(0)
    island = rng.integers(0, 3, size=90).astype(float)
    dataset = pd.DataFrame({"island": island})

    def model(frame: pd.DataFrame) -> np.ndarray:
        codes = frame["island"].to_numpy(int)
        base = np.zeros((len(frame), 3))
        base[codes == 0] = [3.0, 0.0, 0.0]
        base[codes == 1] = [0.0, 1.0, 2.0]
        base[codes == 2] = [1.0, 2.0, 0.0]
        exp = np.exp(base - base.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    configuration = ExplanationConfiguration(
        ClassificationBaseConfiguration(
            model=model, dataset=dataset, class_names=["Adelie", "Chinstrap", "Gentoo"]
        ),
        [CategoricalFeatureConfiguration.from_default(dataset, "island")],
    )
    return ExplanationContext(configuration)


@pytest.mark.parametrize("technique", ["class-violin", "class-box"])
def test_categorical_class_distribution_technique(technique: str) -> None:
    plot = _plot(
        _categorical_classification_context(),
        features="island",
        techniques=[technique],
        categorical_features=["island"],
        distribution=False,
    ).render()
    assert plot.panel().cell(0, 0) is not None


def _density_line(plot: ExplanationGridPlot, feature: str) -> Any:
    """Return the y values of the density line drawn in the first distribution cell."""
    axes = plot.render().panel().distribution_cell(0).ax()  # type: ignore[union-attr]
    return axes.lines[0].get_ydata()


def _expected_density(plot: ExplanationGridPlot, feature: str, kernel: Any) -> Any:
    """Return the KDE line of the feature column with ``kernel`` at the feature values."""
    from fgx.explaining._shared import base_dataframe, feature_column
    from fgx.explaining.layering.DistributionLayer import _kde_curve

    context = plot._context(plot._dataset_labels[0], feature)
    column = feature_column(base_dataframe(context), feature).to_numpy(dtype=float)
    grid = _np.asarray(context.configuration.feature_configurations[0].feature_values, float)
    return _kde_curve(column, grid, kernel=kernel)


def test_pdf_kernel_is_marginal_of_default_kernel(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context, features="x2", distribution_pdf=True, distribution_relative=False
    )
    kernel = plot._context(plot._dataset_labels[0], "x2").configuration.locality("kernel").locality
    # Localities span the studied features only: x2 is dimension 0 of its own context.
    expected = _expected_density(plot, "x2", kernel.marginal(0))
    _np.testing.assert_allclose(_density_line(plot, "x2"), expected)


def test_pdf_kernel_follows_cyclic_localities_override(
    regression_context: ExplanationContext,
) -> None:
    from fgx.mathing.localiting.kerneling import Bandwidth, CyclicKernel, GaussianKernel

    cyclic = CyclicKernel(GaussianKernel(Bandwidth.from_value(1.0)), periods=[6.0])
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["l-PDP"],
        distribution_pdf=True,
        distribution_relative=False,
        localities={"kernel": cyclic},
    )

    expected = _expected_density(plot, "x1", cyclic.marginal(0))
    _np.testing.assert_allclose(_density_line(plot, "x1"), expected)


def test_pdf_kernel_is_none_without_a_kernel_locality(
    regression_context: ExplanationContext,
) -> None:
    from fgx.mathing.localiting import UniformLocality

    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        distribution_pdf=True,
        distribution_relative=False,
        localities={"kernel": UniformLocality()},
    )

    # Without a kernel locality the line is the library default KDE.
    _np.testing.assert_allclose(_density_line(plot, "x1"), _expected_density(plot, "x1", None))


def test_categorical_lpdp_class_weighted_by_categorical_kernel() -> None:
    from fgx.mathing.localiting.kerneling import Bandwidth, CategoricalKernel, GaussianKernel

    kernel = CategoricalKernel(GaussianKernel(Bandwidth.from_value(1.0)), levels=[3], lambdas=[0.1])
    plot = _plot(
        _categorical_classification_context(),
        features="island",
        techniques=[("l-PDP-class", {"categorical_weighted": True})],
        categorical_features=["island"],
        localities={"kernel": kernel},
        distribution=False,
    ).render()
    assert plot.panel().cell(0, 0) is not None


# ---------------------------------------------------------------------------
# Helpers for the v1 options
# ---------------------------------------------------------------------------

import matplotlib.pyplot as _plt  # noqa: E402
import numpy as _np  # noqa: E402
import pandas as _pd  # noqa: E402

from fgx.coring.configuring import (  # noqa: E402
    ExplanationConfiguration as _ExplanationConfiguration,
)
from fgx.coring.configuring.basing import (  # noqa: E402
    RegressionBaseConfiguration as _RegressionBase,
)
from fgx.coring.configuring.featuring import (  # noqa: E402
    CategoricalFeatureConfiguration as _CategoricalConfiguration,
)
from fgx.coring.configuring.featuring import (  # noqa: E402
    NumericalFeatureConfiguration as _NumericalConfiguration,
)
from fgx.explaining.summarizing import FeatureKind as _FeatureKind  # noqa: E402
from fgx.mathing.localiting.kerneling import (  # noqa: E402
    Bandwidth as _Bandwidth,
)
from fgx.mathing.localiting.kerneling import (  # noqa: E402
    CategoricalKernel as _CategoricalKernel,
)
from fgx.mathing.localiting.kerneling import (  # noqa: E402
    CyclicKernel as _CyclicKernel,
)
from fgx.mathing.localiting.kerneling import (  # noqa: E402
    EpanechnikovKernel as _EpanechnikovKernel,
)
from fgx.mathing.localiting.kerneling import (  # noqa: E402
    GaussianKernel as _GaussianKernel,
)
from fgx.mathing.localiting.marginalizing import (  # noqa: E402
    MarginalLocality as _MarginalLocality,
)


def _month_context(calls: list[int] | None = None) -> ExplanationContext:
    """A bike-sharing-like regression with a cyclic month (1..12) and a temperature."""
    rng = _np.random.default_rng(3)
    mnth = _np.tile(_np.arange(1.0, 13.0), 10)
    dataset = _pd.DataFrame({"mnth": mnth, "temp": rng.uniform(0.0, 1.0, mnth.size)})

    def model(frame: _pd.DataFrame) -> _np.ndarray:
        if calls is not None:
            calls.append(len(frame))
        month = frame["mnth"].to_numpy(float)
        return _np.cos(2.0 * _np.pi * (month - 7.0) / 12.0) + frame["temp"].to_numpy(float)

    return ExplanationContext(
        _ExplanationConfiguration(_RegressionBase(model=model, dataset=dataset))
    )


def _segment_x_jumps(axes: object) -> list[float]:
    """Return the x extent of every drawn line segment of the LineCollections of an axes."""
    jumps: list[float] = []
    for collection in axes.collections:  # type: ignore[attr-defined]
        for segment in collection.get_segments():
            if len(segment) >= 2:
                jumps.extend(_np.abs(_np.diff(_np.asarray(segment)[:, 0])).tolist())
    return jumps


# ---------------------------------------------------------------------------
# Feature configurations: categorical_features, cyclic_features, smoothing, grid
# ---------------------------------------------------------------------------


def test_string_column_is_categorical_with_observed_categories(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(
        string_classification_context, features="island", techniques=["PDP-class"]
    ).render()
    configuration = plot._context("dataset", "island").configuration.feature_configurations[0]
    assert isinstance(configuration, _CategoricalConfiguration)
    assert list(configuration.feature_values) == ["Biscoe", "Dream", "Torgersen"]
    assert feature_kind(plot._context("dataset", "island")) is _FeatureKind.CATEGORICAL
    axes = plot.panel().distribution_cell(0).ax()  # type: ignore[union-attr]
    assert list(axes.get_xticks()) == [0.0, 1.0, 2.0]
    assert [tick.get_text() for tick in axes.get_xticklabels()] == ["Biscoe", "Dream", "Torgersen"]


def test_categorical_features_builds_categorical_grid_for_numeric_codes() -> None:
    codes = _np.array([3.0, 1.0, 7.0] * 10)
    dataset = _pd.DataFrame({"code": codes, "x": _np.linspace(0.0, 1.0, 30)})
    context = ExplanationContext(
        _ExplanationConfiguration(
            _RegressionBase(model=lambda frame: frame["code"].to_numpy(float), dataset=dataset)
        )
    )
    plot = _plot(
        context, features="code", techniques=["raw", "PDP"], categorical_features=["code"]
    ).render()
    configuration = plot._context("dataset", "code").configuration.feature_configurations[0]
    assert isinstance(configuration, _CategoricalConfiguration)
    # The model is evaluated at the real categories only, drawn at 0 .. gamma - 1.
    assert list(configuration.feature_values) == [1.0, 3.0, 7.0]
    raw = raw_data(plot._context("dataset", "code"), plot._class_selector)
    assert set(raw.x.tolist()) == {0.0, 1.0, 2.0}
    labels = plot.panel().distribution_cell(0).ax().get_xticklabels()  # type: ignore[union-attr]
    assert [tick.get_text() for tick in labels] == ["1", "3", "7"]


def test_categorical_features_keep_a_given_feature_configuration(
    regression_context: ExplanationContext,
) -> None:
    # x1 is given as a numerical configuration: it is used as is, so it is drawn
    # as a numerical feature.
    plot = _plot(regression_context, features="x1", techniques=["PDP"], categorical_features=["x1"])
    configuration = plot._context("dataset", "x1").configuration.feature_configurations[0]
    assert configuration is regression_context.configuration.feature_configurations[0]
    assert feature_kind(plot._context("dataset", "x1")) is _FeatureKind.NUMERICAL
    assert plot.render().panel().cell(0, 0) is not None


def test_feature_both_cyclic_and_categorical_raises(regression_context: ExplanationContext) -> None:
    with pytest.raises(ValueError, match="both cyclic and categorical"):
        _plot(
            regression_context,
            features="x1",
            categorical_features=["x1"],
            cyclic_features={"x1": 6.0},
        )


def test_cyclic_features_build_a_cyclic_kernel() -> None:
    plot = _plot(
        _month_context(), features="mnth", techniques=["l-PDP"], cyclic_features={"mnth": 12}
    )
    configuration = plot._context("dataset", "mnth").configuration.feature_configurations[0]
    assert isinstance(configuration, _NumericalConfiguration)
    kernel = plot._context("dataset", "mnth").configuration.locality("kernel").locality
    assert isinstance(kernel, _CyclicKernel)
    assert kernel.periods == (12.0,)
    # December and January are neighbors: their l-PDP weights to a January
    # instance are the same as February's.
    january = _np.array([1.0])
    assert kernel.locality(january, _np.array([12.0])) == pytest.approx(
        kernel.locality(january, _np.array([2.0]))
    )


def test_cyclic_l_ice_lines_never_jump_over_clipped_months() -> None:
    plot = _plot(
        _month_context(),
        features="mnth",
        techniques=["l-PDP"],
        cyclic_features={"mnth": 12},
        distribution=False,
        grid_size=100,
    ).render()
    step = 11.0 / 99.0  # a fine 100-point grid over [1, 12]
    jumps = _segment_x_jumps(plot.panel().cell(0, 0).ax())  # type: ignore[union-attr]
    assert jumps
    assert max(jumps) <= step + 1e-9


def test_cyclic_features_apply_to_a_given_feature_configuration(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(regression_context, features="x1", cyclic_features={"x1": 6.0})
    configuration = plot._context("dataset", "x1").configuration.feature_configurations[0]
    assert configuration is regression_context.configuration.feature_configurations[0]
    kernel = plot._context("dataset", "x1").configuration.locality("kernel").locality
    assert isinstance(kernel, _CyclicKernel)
    assert kernel.periods == (6.0,)


@pytest.mark.parametrize(
    ("periods", "error"),
    [({"x1": 0.0}, ValueError), ({"x1": "12"}, TypeError), (["x1"], TypeError)],
)
def test_invalid_cyclic_features_raise(
    regression_context: ExplanationContext, periods: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="cyclic_features"):
        _plot(regression_context, features="x1", cyclic_features=periods)  # type: ignore[arg-type]


def test_cyclic_feature_must_be_numeric(string_classification_context: ExplanationContext) -> None:
    with pytest.raises(ValueError, match="cyclic_features"):
        _plot(string_classification_context, features="island", cyclic_features={"island": 3})


def test_categorical_smoothing_number_applies_to_every_categorical_feature(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(string_classification_context, features="island", categorical_smoothing=1 / 6)
    configuration = plot._context("dataset", "island").configuration.feature_configurations[0]
    assert isinstance(configuration, _CategoricalConfiguration)
    kernel = plot._context("dataset", "island").configuration.locality("kernel").locality
    assert isinstance(kernel, _CategoricalKernel)
    assert kernel.lambdas == (pytest.approx(1 / 6),)
    same = kernel.locality(_np.array([0.0]), _np.array([0.0]))
    other = kernel.locality(_np.array([0.0]), _np.array([1.0]))
    assert same / other == pytest.approx((5 / 6) / (1 / 12))  # paper Eq. (10)


def test_categorical_smoothing_mapping_is_per_feature(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(
        string_classification_context,
        features="island",
        categorical_smoothing={"island": 0.0, "x1": 0.5},  # x1: a column not studied
    )
    kernel = plot._context("dataset", "island").configuration.locality("kernel").locality
    assert kernel.lambdas == (0.0,)


def test_categorical_smoothing_defaults_to_library_value(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(string_classification_context, features="island")
    kernel = plot._context("dataset", "island").configuration.locality("kernel").locality
    assert kernel.lambdas == (0.1,)


@pytest.mark.parametrize(
    ("smoothing", "error"),
    [(-0.1, ValueError), (1.5, ValueError), (True, TypeError), ({"island": "x"}, TypeError)],
)
def test_invalid_categorical_smoothing_raises(
    string_classification_context: ExplanationContext,
    smoothing: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error, match="categorical_smoothing"):
        _plot(
            string_classification_context,
            features="island",
            categorical_smoothing=smoothing,  # type: ignore[arg-type]
        )


def test_categorical_smoothing_above_gamma_bound_raises(
    string_classification_context: ExplanationContext,
) -> None:
    # 3 categories: lambda must be at most 2/3.
    with pytest.raises(ValueError, match="smoothing"):
        _plot(string_classification_context, features="island", categorical_smoothing=0.9)


def test_grid_size_default_is_one_hundred_values(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(string_classification_context, features="x1")
    values = plot._context("dataset", "x1").configuration.feature_configurations[0].feature_values
    assert len(values) == 100
    assert values[0] == 0.0 and values[-1] == 6.0


def test_grid_size_default_studies_every_month_and_grid_size_overrides_it() -> None:
    default = _plot(_month_context(), features="mnth", techniques=["PDP"])
    fine = _plot(_month_context(), features="mnth", techniques=["PDP"], grid_size=30)

    def values(plot: ExplanationGridPlot) -> _np.ndarray:
        configuration = plot._context("dataset", "mnth").configuration
        return _np.asarray(configuration.feature_configurations[0].feature_values)

    _np.testing.assert_array_equal(values(default), _np.arange(1.0, 13.0))
    assert len(values(fine)) == 30


def test_grid_size_sets_the_number_of_grid_values(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(string_classification_context, features="x1", grid_size=25)
    assert (
        len(plot._context("dataset", "x1").configuration.feature_configurations[0].feature_values)
        == 25
    )


def test_grid_size_constant_column_gives_its_single_value() -> None:
    dataset = _pd.DataFrame({"c": _np.full(10, 2.0), "x": _np.linspace(0.0, 1.0, 10)})
    context = ExplanationContext(
        _ExplanationConfiguration(
            _RegressionBase(model=lambda frame: frame["x"].to_numpy(float), dataset=dataset)
        )
    )
    with pytest.warns(UserWarning, match="'c' is constant"):
        plot = _plot(context, features="c", grid_size=7, techniques=["PDP"])
    assert list(
        plot._context("dataset", "c").configuration.feature_configurations[0].feature_values
    ) == [2.0]
    assert plot.render().panel().cell(0, 0) is not None


@pytest.mark.parametrize(("size", "error"), [(1, ValueError), (2.5, TypeError), (True, TypeError)])
def test_invalid_grid_size_raises(
    regression_context: ExplanationContext, size: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="grid_size"):
        _plot(regression_context, features="x1", grid_size=size)  # type: ignore[arg-type]


def test_default_grid_makes_every_m_pdp_bin_a_visible_segment(
    string_classification_context: ExplanationContext,
) -> None:
    from fgx.explaining.layering._shared import bin_segments

    plot = _plot(string_classification_context, features="x1", techniques=["m-PDP"]).render()
    segments = bin_segments(
        explanation_summary(plot._context("dataset", "x1"), "marginal", plot._class_selector)
    )
    assert len(segments) > 1
    assert all(len(xs) >= 2 for xs, _ in segments)


# ---------------------------------------------------------------------------
# Localities
# ---------------------------------------------------------------------------


def test_contexts_keep_their_own_localities(regression_context: ExplanationContext) -> None:
    from fgx.coring.configuring.localiting import LocalityConfiguration

    custom = _GaussianKernel(_Bandwidth.from_value(4.0))
    single = _single_context(
        regression_context, "x1", localities={"kernel": LocalityConfiguration(["x1"], custom)}
    )

    plot = ExplanationGridPlot(single, techniques=["l-PDP"]).render()

    context = plot._context("dataset", "x1")
    assert context is single
    assert context.configuration.locality("kernel").locality is custom


def test_from_default_localities_replace_the_default_kernel(
    regression_context: ExplanationContext,
) -> None:
    override = _GaussianKernel(_Bandwidth.from_value(0.25))

    plot = _plot(
        regression_context, features="x1", techniques=["l-PDP"], localities={"kernel": override}
    ).render()

    configuration = plot._context("dataset", "x1").configuration
    assert configuration.locality("kernel").locality is override
    assert set(configuration.locality_configurations) == {"uniform", "marginal", "kernel"}


def test_localities_per_feature_override_wins(regression_context: ExplanationContext) -> None:
    shared = _GaussianKernel(_Bandwidth.from_value(1.0))
    x2_only = _GaussianKernel(_Bandwidth.from_value(0.04))
    plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["l-PDP"],
        localities={"kernel": shared, "x2": {"kernel": x2_only}},
    ).render()
    localities_x1 = plot._context("dataset", "x1").configuration
    localities_x2 = plot._context("dataset", "x2").configuration
    assert localities_x1.locality("kernel").locality is shared
    assert localities_x2.locality("kernel").locality is x2_only


def test_localities_of_unknown_dimension_are_accepted(
    regression_context: ExplanationContext,
) -> None:
    from fgx.mathing.localiting import UniformLocality

    plot = _plot(regression_context, features="x1", localities={"flat": UniformLocality()})
    configuration = plot._context("dataset", "x1").configuration
    assert "flat" in configuration.locality_configurations


@pytest.mark.parametrize(
    ("localities", "error"),
    [
        ({"kernel": _GaussianKernel(_Bandwidth.from_diagonal([1.0, 1.0]))}, ValueError),
        ({"x1": {"kernel": _GaussianKernel(_Bandwidth.from_diagonal([1.0, 1.0]))}}, ValueError),
        ({"kernel": 1.0}, TypeError),
        ({"x1": {"kernel": "gauss"}}, TypeError),
    ],
)
def test_invalid_localities_raise(
    regression_context: ExplanationContext, localities: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="localities"):
        _plot(regression_context, features="x1", localities=localities)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# NaN gaps, caching and plotly size
# ---------------------------------------------------------------------------


def test_unsupported_values_are_gaps_not_the_pdp(gap_context: ExplanationContext) -> None:
    compact = _EpanechnikovKernel(_Bandwidth.from_value(0.3**2))
    plot = _plot(
        gap_context,
        features="x1",
        techniques=["l-PDP", "l-PDP-std", "m-PDP"],
        localities={"kernel": compact},
        distribution_reliability=True,
    ).render()
    curve = explanation_summary(
        plot._context("dataset", "x1"), "kernel", plot._class_selector
    ).pdp_curve()
    unsupported = (curve.x > 2.0) & (curve.x < 3.0)
    assert _np.isnan(curve.y[unsupported]).all()
    # No l-PDP / l-ICE segment is drawn inside the data gap.
    axes = plot.panel().cell(0, 0).ax()  # type: ignore[union-attr]
    for collection in axes.collections:
        for segment in collection.get_segments():
            middle = _np.asarray(segment)[:, 0].mean()
            assert not 2.0 < middle < 3.0


def test_m_pdp_gap_on_empty_bins(gap_context: ExplanationContext) -> None:
    plot = _plot(gap_context, features="x1", techniques=["m-PDP"], distribution=False).render()
    curve = explanation_summary(
        plot._context("dataset", "x1"), "marginal", plot._class_selector
    ).pdp_curve()
    assert _np.isnan(curve.y).any()
    line = plot.panel().cell(0, 0).ax().lines[0]  # type: ignore[union-attr]
    xdata = _np.asarray(line.get_xdata(), dtype=float)
    ydata = _np.asarray(line.get_ydata(), dtype=float)
    inside = (xdata > 2.0) & (xdata < 3.0)
    assert inside.any()
    assert _np.isnan(ydata[inside]).all()  # the empty bins are a gap
    assert _np.isfinite(ydata[xdata < 0.9]).all()


@pytest.mark.plotly
def test_unsupported_values_are_gaps_on_plotly(gap_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    compact = _EpanechnikovKernel(_Bandwidth.from_value(0.3**2))
    plot = _plot(
        gap_context,
        features="x1",
        techniques=["l-PDP-std", "m-PDP"],
        localities={"kernel": compact},
    ).render("plotly")
    for trace in plot.figure().data:
        if trace.x is None or trace.y is None or trace.type != "scatter":
            continue
        xs = _np.asarray([_np.nan if value is None else value for value in trace.x], dtype=float)
        ys = _np.asarray([_np.nan if value is None else value for value in trace.y], dtype=float)
        drawn = _np.isfinite(xs) & _np.isfinite(ys)
        # A polyline may jump over the gap only through a NaN separator.
        inside = drawn & (xs > 2.0) & (xs < 3.0)
        assert not inside.any()


def test_reference_predictions_are_computed_once() -> None:
    calls: list[int] = []
    context = _month_context(calls)
    _plot(
        context,
        features=["mnth", "temp"],
        techniques=["raw", "PDP", "l-PDP", [("raw", {"size": 12.0}), "PDP", "m-PDP", "l-PDP"]],
    ).render()
    # Full-dataset (120-row) predictions: one call; the rest are the two grids
    # (one value per month, 100 temperatures).
    assert calls.count(120) == 1
    assert sorted(set(calls)) == [120, 120 * 12, 120 * 100]


def test_canvas_of_a_cell_draws_its_row_for_its_feature(
    classification_context: ExplanationContext,
) -> None:
    plot = _plot(classification_context, features="x1", class_selector="class_1")
    canvas = plot.canvas(1, 0)
    assert canvas.label() == "l-ICE + l-PDP"
    assert canvas.drawn_class() == "class_1"
    assert canvas.context() is plot._context("dataset", "x1")
    assert plot.canvas(-1, -1).label() == "m-ICE + m-PDP"
    with pytest.raises(ValueError, match="out of range"):
        plot.canvas(3, 0)


@pytest.mark.plotly
def test_plotly_default_figure_size_matches_cells(regression_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    plot = _plot(regression_context, features=["x1", "x2"], techniques=["PDP", "l-PDP"]).render(
        "plotly"
    )
    layout = plot.figure().layout
    assert layout.width == 800  # 2 columns x 4 in x 100 px
    assert layout.height == round((2 + 0.35) * 2.4 * 100)


# ---------------------------------------------------------------------------
# Class selection, band mode and name validation
# ---------------------------------------------------------------------------


def test_integer_class_selector_picks_the_same_class_everywhere(
    classification_context: ExplanationContext,
) -> None:
    plot = _plot(
        classification_context, features="x1", techniques=["raw", "PDP"], class_selector=1
    ).render()
    base = classification_context.configuration.base_configuration
    expected = base.real_predictions()["class_1"]
    _np.testing.assert_allclose(
        raw_data(plot._context("dataset", "x1"), plot._class_selector).y, expected
    )
    curve = explanation_summary(
        plot._context("dataset", "x1"), "uniform", plot._class_selector
    ).pdp_curve()
    assert curve.y[-1] > curve.y[0]  # class_1 probability rises with x1


@pytest.mark.parametrize(("selector", "error"), [("nope", ValueError), (5, ValueError)])
def test_invalid_class_selector_raises_on_render(
    classification_context: ExplanationContext, selector: object, error: type[Exception]
) -> None:
    plot = _plot(
        classification_context,
        features="x1",
        techniques=["PDP"],
        class_selector=selector,  # type: ignore[arg-type]
    )
    with pytest.raises(error, match="class_selector"):
        plot.render()


def test_band_mode_is_passed_to_band_techniques(regression_context: ExplanationContext) -> None:
    minmax = _plot(regression_context, features="x1", techniques=["l-PDP-std"], band_mode="minmax")
    explicit = _plot(
        regression_context,
        features="x1",
        techniques=[("l-PDP-std", {"mode": "std"})],
        band_mode="minmax",
    )
    assert minmax.canvas(0, 0).layers()[0].style()["mode"] == "minmax"
    assert explicit.canvas(0, 0).layers()[0].style()["mode"] == "std"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"techniques": ["lPDP "]}, "unknown technique"),
        ({"features": "nope"}, "not in dataset"),
        ({"band_mode": "iqr"}, "band_mode"),
        ({"rows": "class"}, "rows"),
    ],
)
def test_invalid_names_raise_on_construction(
    regression_context: ExplanationContext, kwargs: dict[str, object], match: str
) -> None:
    arguments: dict[str, object] = {"features": "x1", **kwargs}
    with pytest.raises(ValueError, match=match):
        _plot(regression_context, **arguments)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Distribution row: K in count units, categorical bars, shared y on plotly
# ---------------------------------------------------------------------------


def test_reliability_line_is_in_count_units_with_the_kernel(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        distribution_reliability=True,
        distribution_relative=False,
        feature_bins={"x1": 4},
    ).render()
    summary = explanation_summary(plot._context("dataset", "x1"), "kernel", plot._class_selector)
    line = plot.panel().distribution_cell(0).ax().lines[-1]  # type: ignore[union-attr]
    # "auto" units with a kernel: K times the bin width (four bins of 1.5 over [0, 6]).
    _np.testing.assert_allclose(line.get_ydata(), summary.normalization_factor() * 1.5)
    assert line.get_xdata().shape == line.get_ydata().shape


def test_reliability_line_is_relative_without_a_kernel(
    regression_context: ExplanationContext,
) -> None:
    from fgx.mathing.localiting.marginalizing import MarginalLocality

    marginal = MarginalLocality(
        [_np.linspace(0.0, 6.0, 4)], dimension_independence="multiplication"
    )
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        distribution_reliability=True,
        localities={"kernel": marginal},
    ).render()
    axes = plot.panel().distribution_cell(0).ax()  # type: ignore[union-attr]
    tallest = max(patch.get_height() for patch in axes.patches)
    # "auto" units without a kernel: K / max K, drawn with its peak at the tallest bar.
    assert float(_np.nanmax(axes.lines[-1].get_ydata())) == pytest.approx(tallest)


def _marginal_x1() -> _MarginalLocality:
    """Return a one-dimensional bin locality over the ``x1`` range (not a kernel)."""
    return _MarginalLocality([_np.linspace(0.0, 6.0, 4)], dimension_independence="multiplication")


def test_reliability_units_relative_peaks_at_the_tallest_bar_with_the_kernel(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        distribution_reliability=True,
        reliability_units="relative",
    ).render()
    summary = explanation_summary(plot._context("dataset", "x1"), "kernel", plot._class_selector)
    axes = plot.panel().distribution_cell(0).ax()  # type: ignore[union-attr]
    tallest = max(patch.get_height() for patch in axes.patches)
    _np.testing.assert_allclose(axes.lines[-1].get_ydata(), summary.reliability() * tallest)
    assert float(_np.nanmax(axes.lines[-1].get_ydata())) == pytest.approx(tallest)


def test_reliability_units_count_draws_the_expected_count_of_a_bin(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        distribution_reliability=True,
        distribution_relative=False,
        reliability_units="count",
        feature_bins={"x1": 4},
    ).render()
    summary = explanation_summary(plot._context("dataset", "x1"), "kernel", plot._class_selector)
    line = plot.panel().distribution_cell(0).ax().lines[-1]  # type: ignore[union-attr]
    # Four equal bins over [0, 6]: K times the bin width 1.5.
    _np.testing.assert_allclose(line.get_ydata(), summary.normalization_factor() * 1.5)


def test_reliability_units_count_is_unused_without_the_reliability_line(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        reliability_units="count",
        localities={"kernel": _marginal_x1()},
    ).render()
    assert len(plot.panel().distribution_cell(0).ax().lines) == 0  # type: ignore[union-attr]


def test_unknown_reliability_units_raise_on_construction_with_the_choices(
    regression_context: ExplanationContext,
) -> None:
    with pytest.raises(ValueError, match="one of 'auto', 'count', 'relative', got 'percent'"):
        _plot(regression_context, features="x1", reliability_units="percent")


def test_reliability_units_count_without_a_kernel_raises_when_built(
    regression_context: ExplanationContext,
) -> None:
    with pytest.raises(ValueError, match="'count' needs the 'kernel' locality to be a kernel"):
        _plot(
            regression_context,
            features="x1",
            techniques=["PDP"],
            distribution_reliability=True,
            reliability_units="count",
            localities={"kernel": _marginal_x1()},
        )


@pytest.mark.plotly
def test_distribution_shared_y_plotly(regression_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP"],
        distribution_shared_y=True,
    ).render("plotly")
    layout = plot.figure().layout
    assert layout.yaxis3.range == layout.yaxis4.range
    assert layout.yaxis3.range[1] > 0.0


# ---------------------------------------------------------------------------
# Paper styling: panel labels, column titles, single legend
# ---------------------------------------------------------------------------


def test_panel_labels_true_letters_every_row(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context, features="x1", techniques=["raw", "PDP"], panel_labels=True
    ).render()
    panel = plot.panel()
    labels = [
        panel.cell(0, 0).ax().get_ylabel(),  # type: ignore[union-attr]
        panel.cell(1, 0).ax().get_ylabel(),  # type: ignore[union-attr]
        panel.distribution_cell(0).ax().get_ylabel(),  # type: ignore[union-attr]
    ]
    assert labels == ["a)", "b)", "c)"]
    assert panel.cell(0, 0).ax().yaxis.label.get_rotation() == 0.0  # type: ignore[union-attr]


def test_panel_labels_custom_texts_and_title_size(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        distribution=False,
        panel_labels=["(i)"],
        title_font_size=21.0,
    ).render()
    label = plot.panel().cell(0, 0).ax().yaxis.label  # type: ignore[union-attr]
    assert label.get_text() == "(i)"
    assert label.get_fontsize() == 21.0


def test_panel_labels_off_by_default_keeps_row_labels(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(regression_context, features="x1", techniques=["PDP"]).render()
    assert plot.panel().cell(0, 0).ax().get_ylabel() == "PDP"  # type: ignore[union-attr]
    assert plot.panel().distribution_cell(0).ax().get_ylabel() == ""  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("labels", "error"), [(["a)"], ValueError), ("ab", TypeError), ([1, 2, 3, 4], TypeError)]
)
def test_invalid_panel_labels_raise(
    regression_context: ExplanationContext, labels: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="panel_labels"):
        _plot(regression_context, features="x1", panel_labels=labels)  # type: ignore[arg-type]


def test_column_titles_on_top_cells(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP", "l-PDP"],
        column_titles=["First", r"\textbf{Second}"],
    ).render()
    panel = plot.panel()
    assert panel.cell(0, 0).ax().get_title() == "First"  # type: ignore[union-attr]
    assert panel.cell(0, 1).ax().get_title() == r"$\mathbf{Second}$"  # type: ignore[union-attr]
    assert panel.cell(1, 0).ax().get_title() == ""  # type: ignore[union-attr]


def test_column_titles_follow_the_column_dimension(regression_context: ExplanationContext) -> None:
    plot = _plot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP", "l-PDP"],
        rows="feature",
        cols="technique",
        column_titles=["PDP", "l-PDP"],
    ).render()
    assert plot.panel().cell(0, 1).ax().get_title() == "l-PDP"  # type: ignore[union-attr]


@pytest.mark.parametrize(("titles", "error"), [(["only one"], ValueError), ("x", TypeError)])
def test_invalid_column_titles_raise(
    regression_context: ExplanationContext, titles: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="column_titles"):
        _plot(
            regression_context,
            features=["x1", "x2"],
            column_titles=titles,  # type: ignore[arg-type]
        )


def test_legend_cell_keeps_one_legend_with_every_class(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(
        string_classification_context,
        features=["x1", "island"],
        techniques=["class-dist", "PDP-class", "l-PDP-class"],
        legend_cell=(0, -1),
        legend_font_size=11.0,
    ).render()
    figure = plot.figure()
    legends = [axes.get_legend() for axes in figure.get_axes() if axes.get_legend() is not None]
    assert len(legends) == 1
    kept = plot.panel().cell(0, 1).ax().get_legend()  # type: ignore[union-attr]
    assert kept is legends[0]
    assert [text.get_text() for text in kept.get_texts()] == ["Adelie", "Chinstrap", "Gentoo"]
    assert all(text.get_fontsize() == 11.0 for text in kept.get_texts())


def test_legend_cell_none_keeps_each_cell_legend(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(
        string_classification_context,
        features=["x1", "island"],
        techniques=["class-dist", "PDP-class"],
        legend_cell=None,
    ).render()
    legends = [axes for axes in plot.figure().get_axes() if axes.get_legend() is not None]
    assert len(legends) >= 2


def test_default_legend_cell_draws_one_legend_top_right(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(
        string_classification_context,
        features=["x1", "island"],
        techniques=["class-dist", "PDP-class", "l-PDP-class"],
    ).render()
    figure_axes = plot.figure().get_axes()
    legends = [axes.get_legend() for axes in figure_axes if axes.get_legend() is not None]
    assert len(legends) == 1
    assert plot.panel().cell(0, 1).ax().get_legend() is legends[0]  # type: ignore[union-attr]


def test_auto_legend_cell_matches_explicit_top_right(
    string_classification_context: ExplanationContext,
) -> None:
    labels = []
    for cell in ("auto", (0, -1)):
        plot = _plot(
            string_classification_context,
            features=["x1", "island"],
            techniques=["class-dist", "PDP-class"],
            legend_cell=cell,
        ).render()
        legend = plot.panel().cell(0, 1).ax().get_legend()  # type: ignore[union-attr]
        labels.append([text.get_text() for text in legend.get_texts()])
    assert labels[0] == labels[1] == ["Adelie", "Chinstrap", "Gentoo"]


def test_auto_legend_cell_without_labelled_series_draws_no_legend(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(regression_context, features="x1", techniques=["PDP"]).render()
    assert all(axes.get_legend() is None for axes in plot.figure().get_axes())


def test_legend_cell_without_labelled_series_draws_no_legend(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(regression_context, features="x1", techniques=["PDP"], legend_cell=(0, 0)).render()
    assert all(axes.get_legend() is None for axes in plot.figure().get_axes())


@pytest.mark.parametrize(
    ("cell", "error"),
    [((3, 0), ValueError), ((0, -2), ValueError), ((0,), TypeError), ("top", TypeError)],
)
def test_invalid_legend_cell_raises(
    regression_context: ExplanationContext, cell: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="legend_cell"):
        _plot(
            regression_context,
            features="x1",
            techniques=["PDP"],
            legend_cell=cell,  # type: ignore[arg-type]
        )


@pytest.mark.plotly
def test_plotly_panel_labels_titles_and_legend(
    string_classification_context: ExplanationContext,
) -> None:
    pytest.importorskip("plotly")
    plot = _plot(
        string_classification_context,
        features=["x1", "island"],
        techniques=["class-dist", "l-PDP-class"],
        panel_labels=True,
        column_titles=["Length", "Island"],
        legend_cell=(0, -1),
        title_font_size=17.0,
    ).render("plotly")
    layout = plot.figure().layout
    texts = [annotation.text for annotation in layout.annotations]
    assert texts == ["a)", "b)", "c)", "Length", "Island"]
    assert all(annotation.font.size == 17.0 for annotation in layout.annotations)
    top_right = plot.figure().get_subplot(1, 2)
    assert layout.legend.x == pytest.approx(top_right.xaxis.domain[1])
    assert layout.legend.y == pytest.approx(top_right.yaxis.domain[1])
    names = {trace.name for trace in plot.figure().data if trace.showlegend}
    assert names == {"Adelie", "Chinstrap", "Gentoo"}


def test_title_font_size_must_be_positive(regression_context: ExplanationContext) -> None:
    with pytest.raises(ValueError, match="title_font_size"):
        _plot(regression_context, features="x1", title_font_size=0.0)


# ---------------------------------------------------------------------------
# Export: figure, to_bytes, save
# ---------------------------------------------------------------------------


def test_figure_is_the_matplotlib_figure(regression_context: ExplanationContext) -> None:
    from matplotlib.figure import Figure

    plot = _plot(regression_context, features="x1", techniques=["PDP"])
    figure = plot.figure()  # renders lazily
    assert isinstance(figure, Figure)
    assert figure is plot.panel().cell(0, 0).ax().get_figure()  # type: ignore[union-attr]


@pytest.mark.plotly
def test_figure_is_the_plotly_figure(regression_context: ExplanationContext) -> None:
    go = pytest.importorskip("plotly.graph_objects")
    plot = _plot(regression_context, features="x1", techniques=["PDP"]).render("plotly")
    assert isinstance(plot.figure(), go.Figure)
    assert plot.figure() is plot.figure()  # one merged figure


@pytest.mark.parametrize(
    ("fmt", "head"), [("png", b"\x89PNG"), ("SVG", b"<?xml"), (".pdf", b"%PDF")]
)
def test_to_bytes_matplotlib(regression_context: ExplanationContext, fmt: str, head: bytes) -> None:
    data = _plot(regression_context, features="x1", techniques=["PDP"]).to_bytes(fmt)
    assert data.startswith(head)


def test_to_bytes_passes_backend_options(regression_context: ExplanationContext) -> None:
    plot = _plot(regression_context, features="x1", techniques=["PDP"])
    assert len(plot.to_bytes("png", dpi=40)) < len(plot.to_bytes("png", dpi=120))


@pytest.mark.plotly
def test_to_bytes_plotly_html_and_json(regression_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    plot = _plot(regression_context, features="x1", techniques=["PDP"]).render("plotly")
    html = plot.to_bytes("html", include_plotlyjs="cdn")
    assert b"<html>" in html and b"plotly" in html
    assert plot.to_bytes("json").startswith(b"{")


def test_to_bytes_unsupported_format_raises(regression_context: ExplanationContext) -> None:
    plot = _plot(regression_context, features="x1", techniques=["PDP"])
    with pytest.raises(ValueError, match="format"):
        plot.to_bytes("docx")


def test_save_accepts_a_path(regression_context: ExplanationContext, tmp_path: object) -> None:
    from pathlib import Path

    target = Path(str(tmp_path)) / "grid.svg"
    _plot(regression_context, features="x1", techniques=["PDP"]).save(target)
    assert target.read_bytes().startswith(b"<?xml")
    _plt.close("all")


def test_reliability_line_matches_numpy_normalization_factor(
    regression_context: ExplanationContext,
) -> None:
    """Over density bars the K line is K / N: the paper's KDE of x_S (paper Eq. (6), |S| = 1)."""
    plot = _plot(
        regression_context,
        features="x2",
        techniques=["PDP"],
        distribution_pdf=True,
        distribution_reliability=True,
        distribution_relative=False,
    ).render()
    data = regression_context.configuration.base_configuration.dataset["x2"].to_numpy(float)
    n = data.size
    # Paper Silverman rule for |S| = 1: h = (4 / (3 N))^(1/5) sigma (ddof=1).
    h = (4.0 / (3.0 * n)) ** (1.0 / 5.0) * data.std(ddof=1)
    line = plot.panel().distribution_cell(0).ax().lines[-1]  # type: ignore[union-attr]
    x = _np.asarray(line.get_xdata(), dtype=float)
    k = _np.exp(-0.5 * ((x[:, None] - data[None, :]) / h) ** 2).sum(axis=1)
    k /= h * _np.sqrt(2.0 * _np.pi)  # K_{x_S} = sum_i K_h(x_S - x_S^(i)) ~= N p(x_S)
    _np.testing.assert_allclose(line.get_ydata(), k / n, rtol=1e-10)


# ---------------------------------------------------------------------------
# kernel and bandwidth_factor
# ---------------------------------------------------------------------------

from fgx.mathing.localiting.kerneling import (  # noqa: E402
    NormalizedGaussianKernel as _NormalizedGaussianKernel,
)
from fgx.mathing.localiting.kerneling import (  # noqa: E402
    TriangularKernel as _TriangularKernel,
)
from fgx.mathing.localiting.kerneling import (  # noqa: E402
    UniformKernel as _UniformKernel,
)


def _lpdp_kernel(plot: ExplanationGridPlot, feature: str) -> object:
    return plot._context("dataset", feature).configuration.locality("kernel").locality


def test_kernel_defaults_keep_the_paper_gaussian_and_silverman_width() -> None:
    context = _month_context()
    plot = _plot(context, features="temp", techniques=["l-PDP"])
    kernel = _lpdp_kernel(plot, "temp")
    assert type(kernel) is _NormalizedGaussianKernel
    data = context.configuration.base_configuration.dataset["temp"].to_numpy(float)
    h = (4.0 / (3.0 * data.size)) ** (1.0 / 5.0) * data.std(ddof=1)
    assert kernel.bandwidth.widths[0] == pytest.approx(h)  # type: ignore[attr-defined]


def test_kernel_and_bandwidth_factor_build_the_lpdp_kernel() -> None:
    context = _month_context()
    default = _plot(context, features="temp", techniques=["l-PDP"])
    plot = _plot(
        context,
        features="temp",
        techniques=["l-PDP"],
        kernel=_EpanechnikovKernel,
        bandwidth_factor=2.0,
    )
    kernel = _lpdp_kernel(plot, "temp")
    assert type(kernel) is _EpanechnikovKernel
    expected = 2.0 * _lpdp_kernel(default, "temp").bandwidth.widths  # type: ignore[attr-defined]
    _np.testing.assert_allclose(kernel.bandwidth.widths, expected)  # type: ignore[attr-defined]
    assert plot.render().panel().cell(0, 0) is not None


@pytest.mark.parametrize(
    "kernel_type",
    [_NormalizedGaussianKernel, _EpanechnikovKernel, _TriangularKernel, _UniformKernel],
)
def test_kernel_keeps_the_cyclic_wrapper(kernel_type: type) -> None:
    plot = _plot(
        _month_context(),
        features="mnth",
        techniques=["l-PDP"],
        cyclic_features={"mnth": 12},
        kernel=kernel_type,
        distribution=False,
    )
    kernel = _lpdp_kernel(plot, "mnth")
    assert isinstance(kernel, _CyclicKernel)
    assert type(kernel.kernel) is kernel_type
    assert kernel.periods == (12.0,)
    assert plot.render().panel().cell(0, 0) is not None


def test_kernel_options_apply_to_a_given_feature_configuration_edge_case(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(regression_context, features="x1", kernel=_UniformKernel, bandwidth_factor=3.0)
    configuration = plot._context("dataset", "x1").configuration.feature_configurations[0]
    assert configuration is regression_context.configuration.feature_configurations[0]
    assert isinstance(_lpdp_kernel(plot, "x1"), _UniformKernel)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"kernel": "cosine"}, TypeError),
        ({"bandwidth_factor": 0.0}, ValueError),
        ({"bandwidth_factor": "2"}, TypeError),
    ],
)
def test_invalid_kernel_options_raise(
    regression_context: ExplanationContext, options: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error, match="kernel|bandwidth_factor"):
        _plot(regression_context, features="x1", **options)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Non-string column labels, such as DataFrame(array)
# ---------------------------------------------------------------------------

from matplotlib.colors import to_hex as _to_hex  # noqa: E402

from fgx.coring.configuring.basing import (  # noqa: E402
    ClassificationBaseConfiguration as _ClassificationBase,
)


def _integer_labelled_context(columns: dict[object, object] | None = None) -> ExplanationContext:
    """A regression context over ``pd.DataFrame(array)``: columns ``0`` and ``1``."""
    rng = _np.random.default_rng(0)
    dataset = _pd.DataFrame(columns if columns is not None else rng.normal(size=(60, 2)))

    def model(frame: _pd.DataFrame) -> _np.ndarray:
        return 2.0 * frame[0].to_numpy(float) + (frame[1] == frame[1].iloc[0]).to_numpy(float)

    return ExplanationContext(
        _ExplanationConfiguration(_RegressionBase(model=model, dataset=dataset))
    )


@pytest.mark.parametrize("features", [["0"], "0", ["0", "1"]])
def test_integer_column_labels_are_named_by_their_string(
    features: str | list[str], tmp_path: object
) -> None:
    plot = _plot(
        _integer_labelled_context(),
        features,
        techniques=[
            "raw",
            "PDP",
            "l-PDP",
            "m-PDP",
            [("raw", {"size": 12.0}), "PDP", "m-PDP", "l-PDP"],
        ],
        distribution_pdf=True,
        distribution_reliability=True,
    )
    path = tmp_path / "integer_labels.png"  # type: ignore[operator]
    plot.save(path)
    assert path.read_bytes()[:4] == b"\x89PNG"
    assert plot.panel().distribution_cell(0).ax().get_xlabel() == "0"  # type: ignore[union-attr]


@pytest.mark.parametrize(("features", "names"), [([0], ["0"]), (0, ["0"]), ([1, "0"], ["1", "0"])])
def test_integer_column_labels_are_accepted_as_features(features: object, names: list[str]) -> None:
    plot = _plot(
        _integer_labelled_context(),
        features,  # type: ignore[arg-type]
        techniques=["PDP"],
    ).render()
    assert plot._features == names
    assert plot.panel().cell(0, 0) is not None


def test_integer_column_labels_with_a_configured_and_a_categorical_column_edge_case() -> None:
    columns = {0: _np.linspace(-1.0, 1.0, 30), 1: _np.array(["a", "b", "c"] * 10, dtype=object)}
    dataset = _pd.DataFrame(columns)
    base = _integer_labelled_context(columns).configuration.base_configuration
    configured = _NumericalConfiguration.from_default(dataset, "0", grid_size=7)
    context = ExplanationContext(_ExplanationConfiguration(base, [configured]))

    plot = _plot(context, [0, 1], techniques=["raw", "PDP"], categorical_features=[1]).render()

    assert (
        raw_data(plot._context("dataset", "0"), plot._class_selector).x.tolist()
        == dataset[0].tolist()
    )
    assert feature_kind(plot._context("dataset", "1")) is _FeatureKind.CATEGORICAL
    assert list(
        plot._context("dataset", "1").configuration.feature_configurations[0].feature_values
    ) == [
        "a",
        "b",
        "c",
    ]


def test_missing_integer_column_label_raises_with_the_feature_names() -> None:
    with pytest.raises(ValueError, match=r"not in dataset 'dataset'; features: \['0', '1'\]"):
        _plot(_integer_labelled_context(), [2])


# ---------------------------------------------------------------------------
# Row labels name the class drawn by one-class techniques
# ---------------------------------------------------------------------------


def _row_labels(plot: ExplanationGridPlot) -> list[str]:
    """Return the y label of the first cell of every main row."""
    panel = plot.panel()
    rows = range(len(plot._entries(plot._rows_kind)))
    return [panel.cell(row, 0).ax().get_ylabel() for row in rows]  # type: ignore[union-attr]


def test_one_class_rows_name_the_second_of_two_classes_by_default(
    classification_context: ExplanationContext,
) -> None:
    plot = _plot(classification_context, "x1")
    assert _row_labels(plot) == [
        "ICE + PDP: P(class_1)",
        "l-ICE + l-PDP: P(class_1)",
        "m-ICE + m-PDP: P(class_1)",
    ]


@pytest.mark.parametrize("selector", ["class_1", 1, -1])
def test_one_class_rows_name_the_selected_class(
    classification_context: ExplanationContext, selector: str | int
) -> None:
    plot = _plot(
        classification_context,
        "x1",
        techniques=["l-PDP-std", [("raw", {"size": 12.0}), "PDP", "m-PDP", "l-PDP"]],
        class_selector=selector,
    )
    assert _row_labels(plot) == [
        "l-PDP-std: P(class_1)",
        "raw + PDP + m-PDP + l-PDP: P(class_1)",
    ]


def test_raw_rows_name_their_class_while_class_rows_and_axis_labels_keep_their_text(
    classification_context: ExplanationContext,
) -> None:
    plot = _plot(
        classification_context,
        "x1",
        techniques=["raw", "PDP", "l-PDP", "PDP-class", "class-dist"],
        axis_labels={"l-PDP": "local"},
    )
    assert _row_labels(plot) == [
        "raw: P(class_1)",
        "PDP: P(class_1)",
        "local",
        "PDP-class",
        "class-dist",
    ]


def test_dollar_signs_in_class_names_are_drawn_as_text(tmp_path: object) -> None:
    dataset = _pd.DataFrame({"x1": _np.linspace(0.0, 1.0, 20)})

    def model(frame: _pd.DataFrame) -> _np.ndarray:
        x1 = frame["x1"].to_numpy(float)
        return _np.column_stack([x1, 1.0 - x1])

    classes = [r"$\alpha_{$", "$5-$10"]
    context = ExplanationContext(
        _ExplanationConfiguration(_ClassificationBase(model, dataset, class_names=classes))
    )
    plot = _plot(context, "x1", techniques=["PDP"])

    plot.save(tmp_path / "dollars.png")  # type: ignore[operator]

    assert _row_labels(plot) == [r"PDP: P(\$5-\$10)"]


def test_regression_rows_and_panel_letters_name_no_class_edge_case(
    regression_context: ExplanationContext, classification_context: ExplanationContext
) -> None:
    regression = _plot(regression_context, "x1", techniques=["PDP"])
    letters = _plot(classification_context, "x1", techniques=["PDP"], panel_labels=True)
    assert _row_labels(regression) == ["PDP"]
    assert _row_labels(letters) == ["a)"]


def test_dataset_rows_name_the_class_of_each_dataset(
    classification_context: ExplanationContext,
) -> None:
    plot = _plot(
        {"train": classification_context, "test": classification_context},
        "x1",
        techniques=["PDP"],
        rows="dataset",
        cols="technique",
    )
    assert _row_labels(plot) == ["train: P(class_1)", "test: P(class_1)"]


def test_rows_drawing_different_classes_name_no_class_edge_case() -> None:
    dataset = _pd.DataFrame({"x1": _np.linspace(0.0, 1.0, 20)})

    def model(frame: _pd.DataFrame) -> _np.ndarray:
        x1 = frame["x1"].to_numpy(float)
        return _np.column_stack([x1, 1.0 - x1])

    contexts = {
        name: ExplanationContext(
            _ExplanationConfiguration(_ClassificationBase(model, dataset, class_names=classes))
        )
        for name, classes in (("a", ["no", "yes"]), ("b", ["yes", "no"]))
    }
    plot = _plot(contexts, "x1", techniques=["PDP"], cols="dataset")
    assert _row_labels(plot) == ["PDP"]


def test_given_context_classification_rows_name_the_class(
    classification_context: ExplanationContext,
) -> None:
    plot = ExplanationGridPlot(classification_context, techniques=["PDP"], class_selector="class_1")
    assert _row_labels(plot) == ["PDP: P(class_1)"]


@pytest.mark.plotly
def test_one_class_rows_name_the_class_on_plotly(
    classification_context: ExplanationContext,
) -> None:
    pytest.importorskip("plotly")
    plot = _plot(classification_context, "x1", techniques=["PDP"]).render("plotly")
    assert plot.figure().layout.yaxis.title.text == "PDP: P(class_1)"


# ---------------------------------------------------------------------------
# close()
# ---------------------------------------------------------------------------


def test_close_releases_the_figure_after_save(
    regression_context: ExplanationContext, tmp_path: object
) -> None:
    before = len(_plt.get_fignums())
    for index in range(3):
        plot = _plot(regression_context, "x1", techniques=["PDP"])
        plot.save(tmp_path / f"loop_{index}.png")  # type: ignore[operator]
        assert len(_plt.get_fignums()) == before + 1
        plot.close()
    assert len(_plt.get_fignums()) == before


def test_close_then_use_draws_the_figure_again(regression_context: ExplanationContext) -> None:
    plot = _plot(regression_context, "x1", techniques=["PDP"])
    first = plot.figure()
    plot.close()
    assert plot.figure() is not first
    assert _plt.fignum_exists(plot.figure().number)  # type: ignore[union-attr]
    plot.close()


def test_close_before_rendering_or_twice_does_nothing_edge_case(
    regression_context: ExplanationContext,
) -> None:
    before = len(_plt.get_fignums())
    plot = _plot(regression_context, "x1", techniques=["PDP"])
    plot.close()
    plot.render()
    plot.close()
    plot.close()
    assert len(_plt.get_fignums()) == before


@pytest.mark.plotly
def test_close_keeps_a_plotly_figure(regression_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    plot = _plot(regression_context, "x1", techniques=["PDP"]).render("plotly")
    figure = plot.figure()
    plot.close()
    assert plot.figure() is figure


# ---------------------------------------------------------------------------
# Argument mistakes
# ---------------------------------------------------------------------------


def test_technique_params_are_checked_against_default_params(
    regression_context: ExplanationContext,
) -> None:
    with pytest.raises(
        ValueError, match=r"\['show_ices'\] for MeanLayer\(uniform\); valid params: "
    ):
        _plot(regression_context, "x1", techniques=[("PDP", {"show_ices": False})])
    with pytest.raises(TypeError, match="must be a dict"):
        _plot(regression_context, "x1", techniques=[("PDP", "show_ice")])  # type: ignore[list-item]


def test_valid_technique_params_reach_the_technique(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        "x1",
        techniques=[("PDP", {"color": "crimson"})],
    ).render()
    axes = plot.panel().cell(0, 0).ax()  # type: ignore[union-attr]
    assert len(axes.collections) == 0
    assert _to_hex(axes.lines[-1].get_color()) == _to_hex("crimson")


def test_a_single_technique_name_is_one_technique(regression_context: ExplanationContext) -> None:
    plot = _plot(regression_context, "x1", techniques="l-PDP")
    assert plot._technique_labels == ["l-PDP"]
    assert plot.render().panel().cell(0, 0) is not None


def test_a_single_categorical_feature_name_is_one_feature_edge_case(
    string_classification_context: ExplanationContext,
) -> None:
    plot = _plot(string_classification_context, "x1", techniques=["PDP"], categorical_features="x1")
    assert feature_kind(plot._context("dataset", "x1")) is _FeatureKind.CATEGORICAL


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"features": []}, "give at least one feature"),
        ({"features": "x1", "techniques": []}, "give at least one technique"),
    ],
)
def test_no_feature_or_no_technique_raises_on_construction(
    regression_context: ExplanationContext, kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _plot(regression_context, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("technique", ["PDP-class", "l-PDP-class", "class-dist"])
def test_class_techniques_on_a_one_column_model_say_they_need_two_classes(
    technique: str,
) -> None:
    dataset = _pd.DataFrame({"x1": _np.linspace(0.0, 1.0, 20)})
    base = _ClassificationBase(lambda frame: frame["x1"].to_numpy(float), dataset)
    plot = _plot(ExplanationContext(_ExplanationConfiguration(base)), "x1", techniques=[technique])
    with pytest.raises(ValueError, match="at least two classes"):
        plot.render()


@pytest.mark.parametrize(
    "option",
    [{"cyclic_features": {0: 4.0}}, {"feature_bins": {0: 5}}, {"axis_labels": {0: "zero"}}],
)
def test_per_feature_options_accept_the_integer_column_label(option: dict[str, Any]) -> None:
    def image(options: dict[str, Any]) -> bytes:
        plot = _plot(_integer_labelled_context(), [0], techniques=["l-PDP"], **options)
        return plot.panel().figure_panel().to_bytes("png")

    name, mapping = next(iter(option.items()))
    by_name = {name: {str(key): value for key, value in mapping.items()}}

    assert image(option) == image(by_name)
    assert image(option) != image({})


# ---------------------------------------------------------------------------
# Axis styling: feature_limits, show_ticks, panel_label_font_size, shared_y="all"
# ---------------------------------------------------------------------------


def _column_axes(plot: ExplanationGridPlot, col: int) -> list[Any]:
    """Return the axes of every cell of one column, the distribution cell last."""
    panel = plot.panel()
    rows = range(len(plot._entries(plot._rows_kind)))
    canvases = [panel.cell(row, col) for row in rows] + [panel.distribution_cell(col)]
    return [canvas.ax() for canvas in canvases]  # type: ignore[union-attr]


def test_feature_limits_set_the_x_range_of_every_cell_of_the_column(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        ["x1", "x2"],
        techniques=["raw", "PDP"],
        feature_limits={"x1": (-5.0, 5.0)},
    ).render()
    assert all(axes.get_xlim() == (-5.0, 5.0) for axes in _column_axes(plot, 0))
    assert all(axes.get_xlim() != (-5.0, 5.0) for axes in _column_axes(plot, 1))


def test_show_ticks_false_removes_every_tick_and_panel_label_font_size_sets_the_letters(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        "x1",
        techniques=["raw", "PDP"],
        show_ticks=False,
        panel_labels=True,
        title_font_size=12.0,
        panel_label_font_size=20.0,
    ).render()
    axes = _column_axes(plot, 0)
    assert all(len(a.get_xticks()) == 0 and len(a.get_yticks()) == 0 for a in axes)
    assert [a.yaxis.label.get_fontsize() for a in axes] == [20.0, 20.0, 20.0]


def test_shared_y_all_gives_every_main_cell_one_range_but_not_the_distribution_row(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context, ["x1", "x2"], techniques=["PDP", "l-PDP-std"], shared_y="all"
    ).render()
    panel = plot.panel()
    main = [panel.cell(row, col).ax().get_ylim() for row in (0, 1) for col in (0, 1)]  # type: ignore[union-attr]
    distribution = panel.distribution_cell(0).ax().get_ylim()  # type: ignore[union-attr]
    assert len(set(main)) == 1
    assert distribution != main[0]


def test_axis_styling_defaults_keep_ticks_and_ranges_edge_case(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(regression_context, "x1", techniques=["PDP"]).render()
    axes = _column_axes(plot, 0)
    assert all(len(a.get_xticks()) > 0 for a in axes)
    assert axes[0].yaxis.label.get_text() == "PDP"


@pytest.mark.plotly
def test_axis_styling_on_plotly(regression_context: ExplanationContext) -> None:
    pytest.importorskip("plotly")
    plot = _plot(
        regression_context,
        ["x1", "x2"],
        techniques=["PDP", "l-PDP"],
        feature_limits={"x1": (-5.0, 5.0)},
        show_ticks=False,
        shared_y="all",
    ).render("plotly")
    layout = plot.figure().layout
    assert tuple(layout.xaxis.range) == (-5.0, 5.0)
    assert layout.xaxis.showticklabels is False
    assert layout.yaxis.showticklabels is False
    assert layout.yaxis4.matches == "y"


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"feature_limits": {"x1": (2.0, 1.0)}}, ValueError, "low < high"),
        ({"feature_limits": {"x1": (0.0, float("inf"))}}, ValueError, "finite"),
        ({"feature_limits": [("x1", (0.0, 1.0))]}, TypeError, "mapping"),
        ({"shared_y": "rows"}, ValueError, "shared_y"),
        ({"panel_label_font_size": 0.0}, ValueError, "panel_label_font_size"),
    ],
)
def test_invalid_axis_styling_raises(
    regression_context: ExplanationContext,
    options: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        _plot(regression_context, "x1", **options)


# ---------------------------------------------------------------------------
# from_default
# ---------------------------------------------------------------------------


def test_from_default_builds_one_context_per_feature_and_dataset(
    regression_context: ExplanationContext,
) -> None:
    base = regression_context.configuration.base_configuration

    plot = ExplanationGridPlot.from_default({"a": base, "b": base}, ["x2", "x1"], grid_size=7)

    assert plot._dataset_labels == ["a", "b"]
    assert plot._features == ["x2", "x1"]
    context = plot._context("b", "x1")
    assert context.configuration.study_features() == ["x1"]
    assert len(plot._context("a", "x2").configuration.feature_configurations[0].feature_values) == 7


def test_from_default_takes_feature_configurations_by_name_edge_case(
    regression_context: ExplanationContext,
) -> None:
    base = regression_context.configuration.base_configuration
    x1 = _NumericalConfiguration("x1", _np.linspace(0.0, 6.0, 5))

    plot = ExplanationGridPlot.from_default(base, x1, techniques=["PDP"])

    assert plot._context("dataset", "x1").configuration.feature_configurations[0] is x1


@pytest.mark.parametrize(
    ("base", "features", "error", "match"),
    [
        ("not a base", "x1", TypeError, "BaseConfiguration"),
        ({}, "x1", ValueError, "empty"),
        ({"a": "not a base"}, "x1", TypeError, "BaseConfiguration"),
        (None, ["x1", "x1"], ValueError, "repeats"),
        (None, "x3", ValueError, "not in dataset"),
    ],
)
def test_from_default_rejects_invalid_bases_or_features(
    regression_context: ExplanationContext,
    base: object,
    features: object,
    error: type[Exception],
    match: str,
) -> None:
    source = regression_context.configuration.base_configuration if base is None else base

    with pytest.raises(error, match=match):
        ExplanationGridPlot.from_default(source, features)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Rows of several techniques
# ---------------------------------------------------------------------------


def test_a_row_of_several_techniques_draws_them_in_one_cell(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(regression_context, "x1", techniques=[["ICE", "PDP"]]).render()
    axes = plot.panel().cell(0, 0).ax()  # type: ignore[union-attr]
    assert len(axes.collections) == 1  # the ICE bundle
    assert len(axes.lines) == 1  # the PDP over it
    assert _row_labels(plot) == ["ICE + PDP"]


def test_default_rows_draw_each_mean_over_its_ice_curves(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(regression_context, "x1")
    assert plot._technique_labels == ["ICE + PDP", "l-ICE + l-PDP", "m-ICE + m-PDP"]


def test_axis_labels_rename_a_row_of_several_techniques_edge_case(
    regression_context: ExplanationContext,
) -> None:
    plot = _plot(
        regression_context,
        "x1",
        techniques=[["l-PDP-std", "l-PDP"], "raw"],
        axis_labels={"l-PDP-std + l-PDP": "l-PDP ± std"},
    )
    assert _row_labels(plot) == ["l-PDP ± std", "raw"]


def test_an_empty_row_of_techniques_raises(regression_context: ExplanationContext) -> None:
    with pytest.raises(ValueError, match="empty row"):
        _plot(regression_context, "x1", techniques=[["PDP"], []])


# ---------------------------------------------------------------------------
# Checks when the grid is built
# ---------------------------------------------------------------------------


def _mixed_base() -> _RegressionBase:
    """A regression over a numerical ``x1``, a month ``mnth`` and a text ``island``."""
    data = _pd.DataFrame(
        {
            "x1": _np.linspace(0.0, 6.0, 24),
            "mnth": _np.tile(_np.arange(1.0, 13.0), 2),
            "island": ["a", "b", "c"] * 8,
        }
    )
    return _RegressionBase(lambda X: X["x1"].to_numpy(float) + X["mnth"].to_numpy(float), data)


@pytest.mark.parametrize(
    "option",
    [
        {"cyclic_features": {"month": 12}},
        {"categorical_features": ["isle"]},
        {"categorical_smoothing": {"isle": 0.2}},
        {"localities": {"x9": {"kernel": _marginal_x1()}}},
    ],
)
def test_from_default_rejects_options_naming_no_column(option: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="not columns of the dataset"):
        ExplanationGridPlot.from_default(_mixed_base(), ["x1", "mnth"], **option)


def test_from_default_accepts_options_naming_columns_it_does_not_study() -> None:
    plot = ExplanationGridPlot.from_default(
        _mixed_base(),
        ["x1"],
        cyclic_features={"mnth": 12},
        categorical_smoothing={"island": 0.2},
        feature_bins={"mnth": 12},
    )

    assert plot.canvas(0, 0).feature() == "x1"


def test_from_default_rejects_smoothing_of_a_studied_numerical_feature() -> None:
    with pytest.raises(ValueError, match=r"numerical feature\(s\) \['x1'\]"):
        ExplanationGridPlot.from_default(
            _mixed_base(), ["x1", "island"], categorical_smoothing={"x1": 0.2}
        )


def test_from_default_rejects_a_cyclic_categorical_column_edge_case() -> None:
    with pytest.raises(ValueError, match="'island' is categorical"):
        ExplanationGridPlot.from_default(_mixed_base(), ["island"], cyclic_features={"island": 3})


def test_grid_rejects_feature_bins_naming_no_column() -> None:
    with pytest.raises(ValueError, match="feature_bins names \\['month'\\]"):
        ExplanationGridPlot.from_default(_mixed_base(), ["mnth"], feature_bins={"month": 12})


def test_grid_rejects_feature_bins_of_a_categorical_feature() -> None:
    with pytest.raises(ValueError, match="'island' is categorical"):
        ExplanationGridPlot.from_default(_mixed_base(), ["island"], feature_bins={"island": 3})


def test_grid_rejects_a_class_technique_on_a_regression_when_built() -> None:
    with pytest.raises(ValueError, match="model is a regression"):
        ExplanationGridPlot.from_default(_mixed_base(), ["x1"], techniques=["PDP-class"])


def test_grid_rejects_a_missing_locality_when_built() -> None:
    from fgx.explaining.layering import MeanLayer

    with pytest.raises(ValueError, match="'gauss' locality"):
        ExplanationGridPlot.from_default(_mixed_base(), ["x1"], techniques=[MeanLayer("gauss")])


def test_grid_rejects_violins_on_a_numerical_column_of_a_mixed_grid(
    string_classification_context: ExplanationContext,
) -> None:
    with pytest.raises(ValueError, match="'x1' is numerical"):
        _plot(string_classification_context, features=["island", "x1"], techniques=["class-violin"])


def test_building_a_grid_does_not_call_the_model_edge_case() -> None:
    calls: list[int] = []
    base = _mixed_base()
    model = base.model

    def counting(X: _pd.DataFrame) -> _np.ndarray:
        calls.append(len(X))
        return model(X)

    base.model = counting
    ExplanationGridPlot.from_default(base, ["x1", "island"], distribution_reliability=True)

    assert calls == []


# ---------------------------------------------------------------------------
# Backend chosen when drawing, keyword-only options, export options
# ---------------------------------------------------------------------------


def test_options_after_the_techniques_are_keyword_only(
    regression_context: ExplanationContext,
) -> None:
    with pytest.raises(TypeError, match="positional"):
        ExplanationGridPlot(regression_context, ["PDP"], "technique")  # type: ignore[misc]


@pytest.mark.plotly
def test_the_backend_of_a_drawn_figure_is_kept(regression_context: ExplanationContext) -> None:
    go = pytest.importorskip("plotly.graph_objects")
    plot = _plot(regression_context, features="x1", techniques=["PDP"]).render("plotly")

    assert isinstance(plot.figure(), go.Figure)
    assert plot.to_bytes("json").startswith(b"{")


@pytest.mark.plotly
def test_asking_for_another_backend_draws_again(
    regression_context: ExplanationContext, tmp_path: Any
) -> None:
    go = pytest.importorskip("plotly.graph_objects")
    plot = _plot(regression_context, features="x1", techniques=["PDP"])
    matplotlib_figure = plot.figure()

    plot.save(tmp_path / "figure.html", backend="plotly")

    assert isinstance(plot.figure(), go.Figure)
    assert not _plt.fignum_exists(matplotlib_figure.number)  # the old figure is closed
    assert b"<html>" in (tmp_path / "figure.html").read_bytes()


def test_unknown_backend_raises_when_drawing(regression_context: ExplanationContext) -> None:
    plot = _plot(regression_context, features="x1", techniques=["PDP"])

    with pytest.raises(ValueError, match="backend"):
        plot.save("figure.png", backend="svg")


def test_save_passes_export_options(regression_context: ExplanationContext, tmp_path: Any) -> None:
    plot = _plot(regression_context, features="x1", techniques=["PDP"])

    plot.save(tmp_path / "small.png", dpi=40)
    plot.save(tmp_path / "large.png", dpi=120)

    assert (tmp_path / "small.png").stat().st_size < (tmp_path / "large.png").stat().st_size
