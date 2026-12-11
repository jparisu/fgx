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
