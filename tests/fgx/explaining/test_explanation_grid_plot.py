"""Unit tests for the ExplanationGridPlot facade."""

from __future__ import annotations

import pytest

from fgx.coring import ExplanationContext
from fgx.explaining import ExplanationGridPlot


def test_defaults_build_technique_rows_single_feature_column(
    regression_context: ExplanationContext,
) -> None:
    plot = ExplanationGridPlot(regression_context, features="x1").render()
    panel = plot.panel()
    # default techniques => 3 rows; single feature => 1 column; distribution on.
    assert panel.cell(0, 0) is not None
    assert panel.cell(2, 0) is not None
    assert panel.distribution_cell(0) is not None


def test_multi_feature_columns(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context, features=["x1", "x2"], techniques=["PDP", "l-PDP"]
    ).render()
    panel = plot.panel()
    assert panel.cell(1, 1) is not None


def test_swapped_binding_features_on_rows(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP", "l-PDP"],
        rows="feature",
        cols="technique",
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_distribution_can_be_disabled(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context, features="x1", techniques=["PDP"], distribution=False
    ).render()
    assert plot.panel().distribution_cell(0) is None


def test_plotly_backend_renders(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context, features="x1", techniques=["PDP", "l-PDP"], backend="plotly"
    ).render()
    assert len(plot.panel().canvas().fig().data) > 0


def test_classification_class_selector(classification_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        classification_context,
        features="x1",
        techniques=["PDP"],
        class_selector="class_1",
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_comparison_technique_cell(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(regression_context, features="x1", techniques=["all"]).render()
    assert plot.panel().cell(0, 0) is not None


def test_stacked_classification_techniques(classification_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        classification_context,
        features="x1",
        techniques=["raw", "PDP-class", "l-PDP-class"],
    ).render()
    assert plot.panel().cell(2, 0) is not None


def test_distribution_pdf_option(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context, features="x1", techniques=["l-PDP"], distribution_pdf=True
    ).render()
    assert plot.panel().distribution_cell(0) is not None


def test_width_height_and_class_density(classification_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        classification_context,
        features="x1",
        techniques=["class-dist", "PDP-class"],
        width=8.0,
        height=6.0,
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_axis_font_size_applies_to_every_cell(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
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
    plot = ExplanationGridPlot(
        classification_context, features="x1", techniques=["class-dist"], legend_font_size=14.0
    ).render()
    legend = plot.panel().cell(0, 0).ax().get_legend()  # type: ignore[union-attr]
    assert legend is not None
    assert all(text.get_fontsize() == 14.0 for text in legend.get_texts())


def test_axis_font_size_plotly_backend(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        backend="plotly",
        axis_font_size=12.0,
        legend_font_size=12.0,  # plotly grid hides legends: accepted, no effect
    ).render()
    layout = plot.panel().canvas().fig().layout
    assert layout.xaxis.tickfont.size == 12.0
    assert layout.yaxis.title.font.size == 12.0


def test_font_sizes_default_keep_technique_legend_size(
    classification_context: ExplanationContext,
) -> None:
    import matplotlib as mpl

    plot = ExplanationGridPlot(classification_context, features="x1", techniques=["class-dist"])
    legend = plot.render().panel().cell(0, 0).ax().get_legend()  # type: ignore[union-attr]
    x_small = mpl.font_manager.FontProperties(size="x-small").get_size()
    assert all(text.get_fontsize() == x_small for text in legend.get_texts())


@pytest.mark.parametrize("name", ["axis_font_size", "legend_font_size"])
@pytest.mark.parametrize("size", [0.0, -3.0])
def test_non_positive_font_size_raises(
    regression_context: ExplanationContext, name: str, size: float
) -> None:
    with pytest.raises(ValueError, match=name):
        ExplanationGridPlot(regression_context, features="x1", **{name: size})


def test_axis_labels_replace_feature_and_technique_names(
    regression_context: ExplanationContext,
) -> None:
    plot = ExplanationGridPlot(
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


def test_axis_labels_plotly_backend(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        backend="plotly",
        axis_labels={"x1": "$x_1$", "PDP": "partial dependence"},
    ).render()
    layout = plot.panel().canvas().fig().layout
    assert layout.xaxis2.title.text == "$x_1$"  # bottom (distribution) row
    assert layout.yaxis.title.text == "partial dependence"


def test_axis_labels_unknown_names_are_ignored(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        axis_labels={"not-a-feature": "unused", "bikes": "unused"},
    ).render()
    assert plot.panel().distribution_cell(0).ax().get_xlabel() == "x1"  # type: ignore[union-attr]


def test_axis_labels_non_string_text_raises(regression_context: ExplanationContext) -> None:
    with pytest.raises(TypeError, match="axis_labels"):
        ExplanationGridPlot(regression_context, features="x1", axis_labels={"x1": 1})  # type: ignore[dict-item]


def test_axis_labels_texttt_becomes_mathtext_and_draws(
    regression_context: ExplanationContext,
) -> None:
    plot = ExplanationGridPlot(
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
    plot = ExplanationGridPlot(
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
    plot = ExplanationGridPlot(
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
        ExplanationGridPlot(regression_context, features="x1", axis_labels={"x1": text})


def test_feature_ticks_set_every_cell_of_the_column(
    regression_context: ExplanationContext,
) -> None:
    plot = ExplanationGridPlot(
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
    plot = ExplanationGridPlot(
        _categorical_classification_context(),
        features="island",
        techniques=["class-violin"],
        categorical_features=["island"],
        distribution=False,
        feature_ticks={"island": names},
    ).render()
    axes = plot.panel().cell(0, 0).ax()  # type: ignore[union-attr]
    assert [tick.get_text() for tick in axes.get_xticklabels()] == list(names.values())


def test_feature_ticks_unknown_feature_and_plotly_are_ignored(
    regression_context: ExplanationContext,
) -> None:
    matplotlib_plot = ExplanationGridPlot(
        regression_context, features="x1", techniques=["PDP"], feature_ticks={"mnth": {1: "Jan"}}
    ).render()
    labels = matplotlib_plot.panel().distribution_cell(0).ax().get_xticklabels()  # type: ignore[union-attr]
    assert "Jan" not in [tick.get_text() for tick in labels]
    plotly_plot = ExplanationGridPlot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        backend="plotly",
        feature_ticks={"x1": {0: "low"}},
    ).render()
    assert plotly_plot.panel().canvas().fig().layout.xaxis.ticktext is None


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
        ExplanationGridPlot(regression_context, features="x1", feature_ticks=ticks)  # type: ignore[arg-type]


def test_plain_stacked_with_reliability_line(classification_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        classification_context,
        features="x1",
        techniques=[("l-PDP-class", {"scale_by_reliability": False})],
        distribution_reliability=True,
    ).render()
    assert plot.panel().distribution_cell(0) is not None


def test_distribution_shared_y_equalizes_ranges(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context,
        features=["x1", "x2"],
        techniques=["PDP"],
        distribution_shared_y=True,
    ).render()
    panel = plot.panel()
    top0 = panel.distribution_cell(0).ax().get_ylim()  # type: ignore[union-attr]
    top1 = panel.distribution_cell(1).ax().get_ylim()  # type: ignore[union-attr]
    assert top0 == top1


def test_top_space_factor_controls_headroom(regression_context: ExplanationContext) -> None:
    tight = ExplanationGridPlot(
        regression_context, features="x1", techniques=["PDP"], top_space_factor=0.05
    ).render()
    loose = ExplanationGridPlot(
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

    # A fixed 3-bin marginal (x2 as one wide bin) overrides the per-dataset default.
    custom = MarginalLocality(
        [np.linspace(0.0, 6.0, 4), np.array([-1e6, 1e6])],
        dimension_independence="multiplication",
    )
    plot = ExplanationGridPlot(
        regression_context,
        features="x1",
        techniques=["m-PDP"],
        localities={"marginal": custom},
    ).render()
    used = plot._feature_context("dataset", "x1").locality_context.registry.get("marginal")
    assert used is custom


def test_feature_bins_override(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context, features="x1", techniques=["PDP"], feature_bins={"x1": 5}
    ).render()
    assert plot.panel().distribution_cell(0) is not None


def test_categorical_feature_forces_categorical_kind(
    regression_context: ExplanationContext,
) -> None:
    plot = ExplanationGridPlot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        categorical_features=["x1"],
        distribution_reliability=True,
    )
    # x1 is numeric but declared categorical, so it is treated as such.
    from fgx.coring.summarizing import FeatureKind

    assert plot._feature_kind("dataset", "x1") is FeatureKind.CATEGORICAL
    plot.render()
    assert plot.panel().distribution_cell(0) is not None


def test_segmented_marginal_mean_renders(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context, features="x1", techniques=["m-PDP"], distribution=False
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_technique_params_override(regression_context: ExplanationContext) -> None:
    plot = ExplanationGridPlot(
        regression_context,
        features="x1",
        techniques=[("PDP", {"curve_color": "crimson"})],
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_unbound_varying_dimension_raises(regression_context: ExplanationContext) -> None:
    # both technique and feature vary, but cols is bound to technique and rows to
    # technique's default? Bind both to same axis leaves feature unbound & varying.
    with pytest.raises(ValueError):
        ExplanationGridPlot(
            regression_context,
            features=["x1", "x2"],
            techniques=["PDP", "l-PDP"],
            cols="technique",
        ).render()


def test_unknown_backend_raises(regression_context: ExplanationContext) -> None:
    with pytest.raises(ValueError):
        ExplanationGridPlot(regression_context, features="x1", backend="svg").render()


def test_pregenerated_explanations_source(regression_context: ExplanationContext) -> None:
    explanations = {
        "PDP": regression_context.generate("uniform"),
        "l-PDP": regression_context.generate("kernel"),
    }
    # A pre-generated single-feature source: build a single-feature context first.
    from fgx.coring.configuring import ConfigurationContext
    from fgx.coring.configuring.featuring import NumericalFeatureConfiguration

    base = regression_context.configuration_context.base_configuration
    single = ConfigurationContext(
        base, [NumericalFeatureConfiguration.from_default(base.dataset, "x1", n_bins=8)]
    )
    single_ec = ExplanationContext(single)
    explanations = {
        "PDP": single_ec.generate("uniform"),
        "l-PDP": single_ec.generate("kernel"),
    }
    plot = ExplanationGridPlot(explanations, features="x1", techniques=["PDP", "l-PDP"]).render()
    # pregenerated => distribution disabled (no base dataset link)
    assert plot.panel().distribution_cell(0) is None


def _categorical_classification_context() -> ExplanationContext:
    import numpy as np
    import pandas as pd

    from fgx.coring.configuring import ConfigurationContext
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

    configuration = ConfigurationContext(
        ClassificationBaseConfiguration(
            model=model, dataset=dataset, class_names=["Adelie", "Chinstrap", "Gentoo"]
        ),
        [CategoricalFeatureConfiguration.from_default(dataset, "island")],
    )
    return ExplanationContext(configuration)


@pytest.mark.parametrize("technique", ["class-violin", "class-box"])
def test_categorical_class_distribution_technique(technique: str) -> None:
    plot = ExplanationGridPlot(
        _categorical_classification_context(),
        features="island",
        techniques=[technique],
        categorical_features=["island"],
        distribution=False,
    ).render()
    assert plot.panel().cell(0, 0) is not None


def test_pdf_kernel_is_marginal_of_default_kernel(regression_context: ExplanationContext) -> None:
    import numpy as np

    plot = ExplanationGridPlot(regression_context, features="x2", distribution_pdf=True)
    label = plot._dataset_labels[0]

    pdf_kernel = plot._pdf_kernel(label, "x2")

    kernel = plot._feature_context(label, "x2").locality_context.registry.get("kernel")
    assert pdf_kernel is not None
    np.testing.assert_allclose(pdf_kernel.bandwidth.matrix, kernel.marginal(1).bandwidth.matrix)


def test_pdf_kernel_follows_cyclic_localities_override(
    regression_context: ExplanationContext,
) -> None:
    from fgx.mathing.localiting.kerneling import Bandwidth, CyclicKernel, GaussianKernel

    cyclic = CyclicKernel(GaussianKernel(Bandwidth.from_diagonal([1.0, 0.5])), periods=[6.0, None])
    plot = ExplanationGridPlot(
        regression_context,
        features="x1",
        techniques=["l-PDP"],
        distribution_pdf=True,
        localities={"kernel": cyclic},
    )

    pdf_kernel = plot._pdf_kernel(plot._dataset_labels[0], "x1")

    assert isinstance(pdf_kernel, CyclicKernel)
    assert pdf_kernel.periods == (6.0,)
    assert plot.render().panel().distribution_cell(0) is not None


def test_pdf_kernel_is_none_without_a_kernel_locality(
    regression_context: ExplanationContext,
) -> None:
    from fgx.mathing.localiting import UniformLocality

    plot = ExplanationGridPlot(
        regression_context,
        features="x1",
        techniques=["PDP"],
        distribution_pdf=True,
        localities={"kernel": UniformLocality()},
    )

    assert plot._pdf_kernel(plot._dataset_labels[0], "x1") is None
    assert plot.render().panel().distribution_cell(0) is not None


def test_categorical_lpdp_class_weighted_by_categorical_kernel() -> None:
    from fgx.mathing.localiting.kerneling import Bandwidth, CategoricalKernel, GaussianKernel

    kernel = CategoricalKernel(GaussianKernel(Bandwidth.from_value(1.0)), levels=[3], lambdas=[0.1])
    plot = ExplanationGridPlot(
        _categorical_classification_context(),
        features="island",
        techniques=[("l-PDP-class", {"categorical_weighted": True})],
        categorical_features=["island"],
        localities={"kernel": kernel},
        distribution=False,
    ).render()
    assert plot.panel().cell(0, 0) is not None
