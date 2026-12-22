"""Integration tests: end-to-end explanation grid plots on both backends."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ExplanationConfiguration  # noqa: E402
from fgx.coring.configuring.basing import (  # noqa: E402
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import (  # noqa: E402
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.explaining import ExplanationGridPlot  # noqa: E402
from fgx.explaining.layering._shared import explanation_summary  # noqa: E402
from fgx.mathing.localiting.kerneling import (  # noqa: E402
    Bandwidth,
    CategoricalKernel,
    CyclicKernel,
    EpanechnikovKernel,
)
from fgx.mathing.randoming import RandomGenerator  # noqa: E402

BACKENDS = ["matplotlib", pytest.param("plotly", marks=pytest.mark.plotly)]


@pytest.fixture(autouse=True)
def _close_figures():  # type: ignore[no-untyped-def]
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


def _require(backend: str) -> None:
    if backend == "plotly":
        pytest.importorskip("plotly")


def _context() -> ExplanationContext:
    rng = np.random.default_rng(0)
    dataset = pd.DataFrame({"x1": np.linspace(0.0, 6.0, 50), "x2": rng.normal(size=50)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    configuration = ExplanationConfiguration(
        RegressionBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=10)],
    )
    return ExplanationContext(configuration)


@pytest.mark.parametrize("backend", BACKENDS)
def test_reference_layout_round_trip(backend: str, tmp_path: Path) -> None:
    _require(backend)
    plot = ExplanationGridPlot(
        _context(),
        techniques=["raw", "PDP", "l-PDP"],
    ).render(backend)
    if backend == "plotly":
        path = tmp_path / "reference_plotly.html"  # static images would need kaleido
    else:
        path = tmp_path / "reference_matplotlib.png"
    plot.save(path)
    assert path.exists() and path.stat().st_size > 0


@pytest.mark.plotly
def test_plotly_grid_has_expected_structure() -> None:
    pytest.importorskip("plotly")
    plot = ExplanationGridPlot(_context(), techniques=["PDP", "l-PDP"]).render("plotly")
    figure = plot.panel().figure_panel().fig()
    # PDP (ICE bundle + curve) + l-PDP (bundled l-ICE + mean) + distribution (hist + rug).
    assert len(figure.data) > 3


# ---------------------------------------------------------------------------
# Penguins: string categorical feature, fitted sklearn Pipeline with OneHotEncoder
# ---------------------------------------------------------------------------


def _penguins_context() -> ExplanationContext:
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from fgx.datasetting.classifying import PenguinsDatasetAsset

    asset = PenguinsDatasetAsset()
    features = asset.feature_dataframe()
    numeric = [column for column in features.columns if column != "island"]
    preprocessing = ColumnTransformer(
        [
            ("island", OneHotEncoder(handle_unknown="ignore"), ["island"]),
            ("numeric", StandardScaler(), numeric),
        ]
    )
    pipeline = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    pipeline.fit(features, asset.target_series())
    # predict_proba of the fitted pipeline: class names come from its classes_.
    return ExplanationContext(
        ExplanationConfiguration(ClassificationBaseConfiguration(pipeline.predict_proba, features))
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_penguins_string_island_end_to_end(backend: str) -> None:
    _require(backend)
    context = _penguins_context()
    plot = ExplanationGridPlot.from_default(
        context.configuration.base_configuration,
        features=["bill_length_mm", "island"],
        techniques=[
            "raw",
            "class-dist",
            "PDP-class",
            ("l-PDP-class", {"categorical_weighted": True}),
        ],
        categorical_smoothing=1 / 6,
        distribution_reliability=True,
        legend_cell=(0, -1),
        panel_labels=True,
    ).render(backend)

    configuration = plot.canvas(0, 1).context().configuration.feature_configurations[0]
    assert isinstance(configuration, CategoricalFeatureConfiguration)
    assert list(configuration.feature_values) == ["Biscoe", "Dream", "Torgersen"]
    kernel = plot.canvas(0, 1).context().configuration.locality("kernel").locality
    assert isinstance(kernel, CategoricalKernel)
    classes = context.configuration.base_configuration.classes()
    assert classes == ["Adelie", "Chinstrap", "Gentoo"]

    if backend == "matplotlib":
        bottom = plot.panel().distribution_cell(1).ax()  # type: ignore[union-attr]
        assert [tick.get_text() for tick in bottom.get_xticklabels()] == [
            "Biscoe",
            "Dream",
            "Torgersen",
        ]
        legends = [axes.get_legend() for axes in plot.figure().get_axes() if axes.get_legend()]
        assert len(legends) == 1
        assert [text.get_text() for text in legends[0].get_texts()] == classes
        assert plot.to_bytes("png").startswith(b"\x89PNG")
    else:
        layout = plot.figure().layout
        island_axes = [
            axis
            for name, axis in layout.to_plotly_json().items()
            if name.startswith("xaxis") and axis.get("ticktext") is not None
        ]
        assert island_axes
        assert all(
            list(axis["ticktext"]) == ["Biscoe", "Dream", "Torgersen"] for axis in island_axes
        )
        assert {trace.name for trace in plot.figure().data if trace.showlegend} == set(classes)
        assert b"Torgersen" in plot.to_bytes("html", include_plotlyjs=False)


# ---------------------------------------------------------------------------
# Bike-sharing-like data: cyclic month
# ---------------------------------------------------------------------------


def _bikes_like_context() -> ExplanationContext:
    rng = RandomGenerator(7)
    n_days = 365
    month = np.clip(np.floor(np.arange(n_days) / 30.42) + 1.0, 1.0, 12.0)
    temp = 0.5 - 0.35 * np.cos(2.0 * np.pi * (month - 1.0) / 12.0) + rng.normal(0.0, 0.05, n_days)
    hum = rng.uniform(0.3, 0.9, n_days)
    dataset = pd.DataFrame({"temp": temp, "hum": hum, "mnth": month})

    def model(frame: pd.DataFrame) -> np.ndarray:
        season = np.cos(2.0 * np.pi * (frame["mnth"].to_numpy(float) - 7.0) / 12.0)
        return (
            4000.0
            + 3000.0 * frame["temp"].to_numpy(float)
            + 800.0 * season
            - 900.0 * frame["hum"].to_numpy(float)
        )

    return ExplanationContext(
        ExplanationConfiguration(RegressionBaseConfiguration(model=model, dataset=dataset))
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_bikes_like_cyclic_month(backend: str) -> None:
    _require(backend)
    plot = ExplanationGridPlot.from_default(
        _bikes_like_context().configuration.base_configuration,
        features=["temp", "hum", "mnth"],
        techniques=[["raw", "ICE", "PDP"], "l-PDP", "m-PDP", ["l-PDP-std", "l-PDP"]],
        cyclic_features={"mnth": 12},
        feature_ticks={"mnth": {2: "Feb", 5: "May", 8: "Aug", 11: "Nov"}},
        distribution_pdf=True,
        column_titles=["Temperature", "Humidity", "Month"],
    ).render(backend)

    month = plot.canvas(0, 2).context()
    kernel = month.configuration.locality("kernel").locality
    assert isinstance(kernel, CyclicKernel) and kernel.periods == (12.0,)
    january = kernel.locality(np.array([1.0]), np.array([12.0]))
    assert january == pytest.approx(kernel.locality(np.array([1.0]), np.array([2.0])))
    curve = explanation_summary(month, "kernel").pdp_curve()
    assert np.isfinite(curve.y).all()

    if backend == "matplotlib":
        grid = month.configuration.feature_configurations[0].feature_values
        step = float(np.max(np.diff(np.asarray(grid, dtype=float))))
        axes = plot.panel().cell(1, 2).ax()  # type: ignore[union-attr]
        for collection in axes.collections:
            for segment in collection.get_segments():
                assert np.max(np.abs(np.diff(np.asarray(segment)[:, 0]))) <= step + 1e-9
        assert plot.panel().cell(0, 2).ax().get_title() == "Month"  # type: ignore[union-attr]
        assert plot.to_bytes("svg").startswith(b"<?xml")
    else:
        texts = [annotation.text for annotation in plot.figure().layout.annotations]
        assert texts == ["Temperature", "Humidity", "Month"]
        assert plot.to_bytes("json").startswith(b"{")


# ---------------------------------------------------------------------------
# NaN gaps where no instance supports a value
# ---------------------------------------------------------------------------


def _gap_context() -> ExplanationContext:
    x1 = np.concatenate([np.linspace(0.0, 1.0, 40), np.linspace(4.0, 5.0, 40)])
    dataset = pd.DataFrame({"x1": x1, "x2": np.tile(np.linspace(-1.0, 1.0, 40), 2)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        probability = 1.0 / (1.0 + np.exp(-(frame["x1"].to_numpy(float) - 2.5)))
        return np.column_stack([probability, 1.0 - probability])

    return ExplanationContext(
        ExplanationConfiguration(
            ClassificationBaseConfiguration(model=model, dataset=dataset, class_names=["a", "b"])
        )
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_nan_gaps_render_on_every_technique(backend: str) -> None:
    _require(backend)
    plot = ExplanationGridPlot.from_default(
        _gap_context().configuration.base_configuration,
        features="x1",
        techniques=[
            ["ICE", "PDP"],
            ["l-ICE", "l-PDP"],
            ["l-PDP-std", "l-PDP"],
            ["m-ICE", "m-PDP"],
            ["raw", "PDP", "m-PDP", "l-PDP"],
            ("l-PDP-class", {"show_boundary_std": True}),
        ],
        localities={"kernel": EpanechnikovKernel(Bandwidth.from_value(0.09))},
        distribution_reliability=True,
        distribution_pdf=True,
    ).render(backend)
    for locality in ("kernel", "marginal"):
        curve = explanation_summary(plot.canvas(0, 0).context(), locality).pdp_curve()
        gap = (curve.x > 2.0) & (curve.x < 3.0)
        assert np.isnan(curve.y[gap]).all()
    assert plot.to_bytes("png" if backend == "matplotlib" else "html")
