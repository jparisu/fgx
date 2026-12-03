"""Integration tests: end-to-end 3D distribution-surface plots on both backends."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from fgx.coring import ExplanationContext  # noqa: E402
from fgx.coring.configuring import ConfigurationContext  # noqa: E402
from fgx.coring.configuring.basing import RegressionBaseConfiguration  # noqa: E402
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration  # noqa: E402
from fgx.explaining import FeatureDistributionSurfacePlot  # noqa: E402

N_BINS = 10


def _context() -> ExplanationContext:
    rng = np.random.default_rng(1)
    dataset = pd.DataFrame({"x1": np.linspace(-3.0, 3.0, 100), "x2": rng.normal(size=100)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    configuration = ConfigurationContext(
        RegressionBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=N_BINS)],
    )
    return ExplanationContext(configuration)


@pytest.mark.parametrize("technique", ["PDP", "l-PDP", "m-PDP"])
def test_surface_matplotlib_round_trip(technique: str, tmp_path: Path) -> None:
    plot = FeatureDistributionSurfacePlot(_context(), "x1", technique=technique)
    path = tmp_path / f"surface_{technique}.png"
    plot.save(str(path))
    assert path.exists() and path.stat().st_size > 0
    matplotlib.pyplot.close(plot.canvas().ax().get_figure())


@pytest.mark.parametrize("technique", ["PDP", "l-PDP", "m-PDP"])
def test_surface_plotly_structure(technique: str) -> None:
    plot = FeatureDistributionSurfacePlot(
        _context(), "x1", technique=technique, backend="plotly"
    ).render()
    figure = plot.canvas().fig()
    # mesh + outline per ridge, plus ground scatter, ground line, and the
    # normalization-factor wall (mesh + line).
    assert len(figure.data) == 2 * N_BINS + 4
