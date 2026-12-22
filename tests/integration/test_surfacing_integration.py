"""Integration tests: end-to-end 3D distribution-surface plots on both backends."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ExplanationConfiguration  # noqa: E402
from fgx.coring.configuring.basing import RegressionBaseConfiguration  # noqa: E402
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402
from fgx.explaining._surfacing import FeatureDistributionSurfacePlot  # noqa: E402

N_BINS = 10


def _context() -> ExplanationContext:
    rng = np.random.default_rng(1)
    dataset = pd.DataFrame({"x1": np.linspace(-3.0, 3.0, 100), "x2": rng.normal(size=100)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    configuration = ExplanationConfiguration(
        RegressionBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=N_BINS)],
    )
    return ExplanationContext(configuration)


@pytest.mark.parametrize("technique", ["PDP", "l-PDP", "m-PDP"])
def test_surface_matplotlib_round_trip(technique: str, tmp_path: Path) -> None:
    plot = FeatureDistributionSurfacePlot(_context(), technique=technique)
    path = tmp_path / f"surface_{technique}.png"
    plot.save(str(path))
    assert path.exists() and path.stat().st_size > 0
    matplotlib.pyplot.close(plot.panel().ax().get_figure())


@pytest.mark.plotly
@pytest.mark.parametrize("technique", ["PDP", "l-PDP", "m-PDP"])
def test_surface_plotly_structure(technique: str) -> None:
    pytest.importorskip("plotly")
    plot = FeatureDistributionSurfacePlot(
        _context(), technique=technique, backend="plotly"
    ).render()
    figure = plot.panel().fig()
    # mesh + outline per ridge, plus ground scatter, ground line, and the
    # normalization-factor wall (mesh + line).
    assert len(figure.data) == 2 * N_BINS + 4


def _gap_context() -> ExplanationContext:
    x1 = np.concatenate([np.linspace(-3.0, -1.0, 50), np.linspace(1.5, 3.0, 50)])
    dataset = pd.DataFrame({"x1": x1, "x2": np.tile(np.linspace(-1.0, 1.0, 50), 2)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    return ExplanationContext(
        ExplanationConfiguration(RegressionBaseConfiguration(model=model, dataset=dataset))
    )


@pytest.mark.parametrize(
    "backend", ["matplotlib", pytest.param("plotly", marks=pytest.mark.plotly)]
)
def test_surface_m_pdp_with_empty_bins_round_trip(backend: str) -> None:
    if backend == "plotly":
        pytest.importorskip("plotly")
    base = _gap_context().configuration.base_configuration
    plot = FeatureDistributionSurfacePlot.from_default(
        base, "x1", technique="m-PDP", backend=backend
    )
    data = plot.to_bytes("png" if backend == "matplotlib" else "html")
    assert len(data) > 0
    if backend == "matplotlib":
        matplotlib.pyplot.close(plot.panel().ax().get_figure())
