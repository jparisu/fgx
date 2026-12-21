"""Integration tests: the paper notebook ``resources/lpdp_paper_experiments.ipynb``.

The notebook draws the eleven figures of the paper. These tests check its
layout (an imports cell, a constants cell, then one cell per dataset and one
per figure), that every code cell compiles, that the real-data models are
searched by cross-validation on a 2/3 split, and that the toy cells redraw the
published toy figures pixel for pixel. The model searches are not run here;
run the notebook for them.
"""

from __future__ import annotations

import ast
import json
import os
import re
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


def _constants() -> dict[str, Any]:
    """Run the imports and constants cells (in the working directory) and return their names."""
    namespace: dict[str, Any] = {}
    for index, source in enumerate(_code_cells()[:2]):
        exec(compile(source, f"<cell {index}>", "exec"), namespace)
    return namespace


def _pinned_version(package: str) -> str | None:
    for line in _REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        if line.lower().startswith(f"{package}=="):
            return line.split("==", 1)[1].strip()
    return None


def test_notebook_is_saved_without_outputs_with_the_python3_kernel() -> None:
    notebook = _notebook()
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]

    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    assert all(cell["outputs"] == [] and cell["execution_count"] is None for cell in code)


def test_first_code_cells_hold_the_imports_then_the_constants() -> None:
    imports, constants = (ast.parse(source) for source in _code_cells()[:2])

    assert all(isinstance(node, ast.Import | ast.ImportFrom) for node in imports.body)
    assigned = {
        target.id
        for node in constants.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert {"SEED", "OUTPUT_DIR", "CV_FOLDS", "N_SAMPLES", "BIKES_TEST_SIZE"} <= assigned
    assert not any(isinstance(node, ast.FunctionDef | ast.Import) for node in constants.body)


def test_every_figure_is_saved_once_with_its_paper_name_and_shown() -> None:
    saved = [
        match
        for source in _code_cells()
        for match in re.findall(r'OUTPUT_DIR / "(\w+)\.png"', source)
    ]
    figure_cells = [source for source in _code_cells() if "plot.save(" in source]

    assert saved == list(FIGURE_NAMES)
    assert all("plot.show()" in source for source in figure_cells)


def test_real_data_models_are_searched_by_cv_with_their_split_and_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    constants = _constants()
    model_cells = [source for source in _code_cells() if "SklearnModelBuilder" in source]

    assert constants["BIKES_TEST_SIZE"] == pytest.approx(1 / 3)
    assert constants["PENGUINS_TEST_SIZE"] == pytest.approx(1 / 2)
    assert constants["CV_FOLDS"] == 5
    assert constants["ENCODING"] == {"random_forest": "ordinal", "mlp": "onehot", "knn": "onehot"}
    assert len(constants["BIKES_MODEL_FEATURES"]) == 11
    assert "atemp" not in constants["BIKES_MODEL_FEATURES"]
    assert len(model_cells) == 6
    for source in model_cells:
        assert "search=" in source and "cv=CV_FOLDS" in source and "rng=SEED" in source
        assert "categorical_encoding=ENCODING[" in source
        assert 'base_configuration("test")' in source
    bikes, penguins = model_cells[:3], model_cells[3:]
    assert all("test_size=BIKES_TEST_SIZE" in source for source in bikes)
    assert all("category_order=BIKES_CATEGORY_ORDER" in source for source in bikes)
    assert all("test_size=PENGUINS_TEST_SIZE" in source for source in penguins)
    assert any("BikeSharingDatasetAsset(features=BIKES_MODEL_FEATURES)" in s for s in _code_cells())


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
