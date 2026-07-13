"""Integration tests: end-to-end explanation grid plots on both backends."""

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
from fgx.explaining import ExplanationGridPlot  # noqa: E402


def _context() -> ExplanationContext:
    rng = np.random.default_rng(0)
    dataset = pd.DataFrame({"x1": np.linspace(0.0, 6.0, 50), "x2": rng.normal(size=50)})

    def model(frame: pd.DataFrame) -> np.ndarray:
        return np.sin(frame["x1"].to_numpy(float)) + 0.3 * frame["x2"].to_numpy(float)

    configuration = ConfigurationContext(
        RegressionBaseConfiguration(model=model, dataset=dataset),
        [NumericalFeatureConfiguration.from_default(dataset, "x1", n_bins=10)],
    )
    return ExplanationContext(configuration)


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_reference_layout_round_trip(backend: str, tmp_path: Path) -> None:
    plot = ExplanationGridPlot(
        _context(),
        features="x1",
        techniques=["raw", "PDP", "l-PDP"],
        backend=backend,
    )
    path = tmp_path / f"reference_{backend}.png"
    plot.save(str(path))
    assert path.exists() and path.stat().st_size > 0


def test_plotly_grid_has_expected_structure() -> None:
    plot = ExplanationGridPlot(
        _context(), features="x1", techniques=["PDP", "l-PDP"], backend="plotly"
    ).render()
    figure = plot.panel().canvas().fig()
    # PDP (band=2 + curve=1) + l-PDP (ice lines + mean) + distribution (hist + rug).
    assert len(figure.data) > 3
