"""Tests for the Layer base class and the layer registry."""

from __future__ import annotations

from typing import Any

import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.explaining.layering import (
    BandLayer,
    ClassDensityLayer,
    ClassDistributionLayer,
    ClassStackLayer,
    DistributionLayer,
    IceLayer,
    Layer,
    LayerRegistry,
    MeanLayer,
    PointsLayer,
    build_default_registry,
)
from fgx.visualizing import Line, LineParameter, MatplotlibPanel
from fgx.visualizing.elementing.paneling import Panel


class _DiagonalLayer(Layer):
    """A custom layer: one diagonal line."""

    def default_params(self) -> dict[str, Any]:
        return {"linewidth": 1.0}

    def draw(
        self, context: ExplanationContext, panel: Panel, class_selector: str | int | None = None
    ) -> None:
        panel.draw(Line([0.0, 1.0], [0.0, 1.0], LineParameter(linewidth=self.style()["linewidth"])))


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------


def test_layer_style_is_the_defaults_updated_with_the_params() -> None:
    layer = IceLayer("kernel", {"alpha": 0.3})
    assert layer.params() == {"alpha": 0.3}
    assert layer.style()["alpha"] == 0.3
    assert layer.style()["mode"] == "width"
    assert layer.locality() == "kernel"


def test_layer_with_params_returns_a_new_layer() -> None:
    layer = MeanLayer("uniform", {"linewidth": 1.0})
    thicker = layer.with_params({"linewidth": 4.0, "color": "red"})
    assert thicker.style()["linewidth"] == 4.0
    assert thicker.style()["color"] == "red"
    assert layer.style()["linewidth"] == 1.0
    assert isinstance(thicker, MeanLayer)


def test_layer_label_names_the_class_and_the_locality_edge_case() -> None:
    assert IceLayer("kernel").label() == "IceLayer(kernel)"
    assert PointsLayer().label() == "PointsLayer"


def test_layer_rejects_unknown_params_with_the_valid_names() -> None:
    with pytest.raises(ValueError, match=r"unknown param\(s\) \['ice_alpha'\].*alpha"):
        IceLayer("uniform", {"ice_alpha": 0.2})
    with pytest.raises(ValueError, match="unknown"):
        MeanLayer().with_params({"bogus": 1})


def test_layer_rejects_params_and_localities_of_the_wrong_type() -> None:
    with pytest.raises(TypeError, match="dict"):
        BandLayer("uniform", ["mode"])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="locality"):
        IceLayer(3)  # type: ignore[arg-type]


def test_custom_layer_draws_on_a_panel(
    regression: ExplanationContext, mpl_panel: MatplotlibPanel
) -> None:
    _DiagonalLayer(None, {"linewidth": 3.0}).draw(regression, mpl_panel)
    assert mpl_panel.ax().lines[0].get_linewidth() == 3.0
    assert _DiagonalLayer().draws_one_class() is False


@pytest.mark.parametrize(
    ("layer", "one_class"),
    [
        (PointsLayer(), True),
        (IceLayer(), True),
        (MeanLayer(), True),
        (BandLayer(), True),
        (ClassStackLayer(), False),
        (ClassDensityLayer(), False),
        (ClassDistributionLayer(), False),
        (DistributionLayer(), False),
    ],
)
def test_layers_say_whether_they_draw_one_class(layer: Layer, one_class: bool) -> None:
    assert layer.draws_one_class() is one_class


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "kind", "locality"),
    [
        ("PDP", MeanLayer, "uniform"),
        ("m-PDP", MeanLayer, "marginal"),
        ("l-PDP", MeanLayer, "kernel"),
        ("ICE", IceLayer, "uniform"),
        ("m-ICE", IceLayer, "marginal"),
        ("l-ICE", IceLayer, "kernel"),
        ("PDP-std", BandLayer, "uniform"),
        ("m-PDP-std", BandLayer, "marginal"),
        ("l-PDP-std", BandLayer, "kernel"),
        ("raw", PointsLayer, None),
        ("PDP-class", ClassStackLayer, "uniform"),
        ("l-PDP-class", ClassStackLayer, "kernel"),
        ("class-dist", ClassDensityLayer, None),
        ("class-violin", ClassDistributionLayer, None),
        ("class-box", ClassDistributionLayer, None),
        ("distribution", DistributionLayer, "kernel"),
    ],
)
def test_registry_names_one_layer_for_one_locality(
    name: str, kind: type[Layer], locality: str | None
) -> None:
    layer = LayerRegistry.get(name)
    assert isinstance(layer, kind)
    assert layer.locality() == locality


def test_registry_keeps_the_old_aliases_as_layer_names() -> None:
    assert LayerRegistry.get("lpdp") is LayerRegistry.get("l-PDP")
    assert LayerRegistry.get("l-PDP-band") is LayerRegistry.get("l-PDP-std")
    assert LayerRegistry.get("scatter") is LayerRegistry.get("raw")


def test_registry_follows_the_paper_for_the_class_stacks() -> None:
    assert LayerRegistry.get("l-PDP-class").style()["categorical_weighted"] is True
    assert LayerRegistry.get("PDP-class").style()["categorical_weighted"] is False
    assert LayerRegistry.get("class-box").style()["kind"] == "box"


def test_fresh_registry_takes_custom_layers_edge_case() -> None:
    registry = build_default_registry()
    registry.register("diagonal", _DiagonalLayer())
    assert "diagonal" in registry
    assert "diagonal" not in LayerRegistry


def test_registry_has_no_comparison_name() -> None:
    assert "all" not in LayerRegistry
    with pytest.raises(KeyError):
        LayerRegistry.get("all")


# ---------------------------------------------------------------------------
# Layer.check
# ---------------------------------------------------------------------------


def test_check_passes_when_the_context_has_the_locality(regression: ExplanationContext) -> None:
    MeanLayer("kernel").check(regression)
    IceLayer("uniform").check(regression)


def test_check_passes_for_layers_without_locality(regression: ExplanationContext) -> None:
    PointsLayer().check(regression)
    _DiagonalLayer().check(regression)


def test_check_accepts_a_custom_locality_name_edge_case(regression: ExplanationContext) -> None:
    configuration = regression.configuration
    localities = {"wide": configuration.locality("kernel")}
    context = ExplanationContext(
        ExplanationConfiguration(
            configuration.base_configuration, configuration.feature_configurations, localities
        )
    )

    MeanLayer("wide").check(context)
    with pytest.raises(ValueError, match="'kernel' locality"):
        MeanLayer("kernel").check(context)


def test_check_rejects_a_missing_locality(regression: ExplanationContext) -> None:
    with pytest.raises(ValueError, match=r"'gauss' locality.*\['uniform', 'marginal', 'kernel'\]"):
        MeanLayer("gauss").check(regression)
