"""Integration tests: the paper notebook ``resources/lpdp_paper_experiments.ipynb``.

The notebook draws the eleven figures of the paper. These tests check that
every code cell compiles and that the toy cells redraw the published toy
figures pixel for pixel. The real-data cells are not run here; run the
notebook for them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.image
import matplotlib.pyplot as plt
import numpy as np
import pytest

_RESOURCES = Path(__file__).resolve().parents[2] / "resources"
_NOTEBOOK = _RESOURCES / "lpdp_paper_experiments.ipynb"
_FIGURES = _RESOURCES / "paper_figures"
_REQUIREMENTS = _RESOURCES / "paper_requirements.txt"

FIGURE_NAMES = (
    "uniform_pdp",
    "non_uniform_pdp",
    "lpdp",
    "all",
    "classification_nonuniform",
    "bikes_all",
    "bikes_mlp",
    "bikes_knn",
    "penguins",
    "penguins_mlp",
    "penguins_knn",
)
"""Every figure of the paper, in the order of the notebook."""

TOY_FIGURES = FIGURE_NAMES[:5]
"""Figures of the toy datasets (Sections 3 and 4), drawn without a trained model."""

_REAL_DATA = ("SklearnModelBuilder", "BikeSharingDatasetAsset", "PenguinsDatasetAsset")
"""Text that marks the cells of the real datasets, skipped by the toy run."""

pytestmark = pytest.mark.skipif(
    not _NOTEBOOK.exists(), reason="the paper notebook is not in the source distribution"
)


def _notebook() -> dict[str, Any]:
    result: dict[str, Any] = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))
    return result


def _code_cells() -> list[str]:
    return ["".join(cell["source"]) for cell in _notebook()["cells"] if cell["cell_type"] == "code"]


def _pinned_version(package: str) -> str | None:
    for line in _REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        if line.lower().startswith(f"{package}=="):
            return line.split("==", 1)[1].strip()
    return None


def test_every_code_cell_compiles() -> None:
    for index, source in enumerate(_code_cells()):
        compile(source, f"<cell {index}>", "exec")


@pytest.mark.filterwarnings("ignore:.*non-interactive:UserWarning")
def test_toy_cells_redraw_the_published_toy_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    for index, source in enumerate(_code_cells()):
        if any(marker in source for marker in _REAL_DATA):
            continue
        exec(compile(source, f"<cell {index}>", "exec"), namespace)
        plt.close("all")

    drawn = {path.stem for path in (tmp_path / "paper_figures").glob("*.png")}
    assert drawn == set(TOY_FIGURES)
    if matplotlib.__version__ != _pinned_version("matplotlib") or os.name != "posix":
        pytest.skip("pixels are compared with the pinned matplotlib on Linux or macOS only")
    for name in TOY_FIGURES:
        published = matplotlib.image.imread(_FIGURES / f"{name}.png")
        redrawn = matplotlib.image.imread(tmp_path / "paper_figures" / f"{name}.png")
        np.testing.assert_array_equal(redrawn, published, err_msg=name)
