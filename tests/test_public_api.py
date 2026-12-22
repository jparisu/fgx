"""Tests for the lazily imported top-level names of :mod:`fgx`."""

from __future__ import annotations

import subprocess
import sys

import pytest

import fgx


def test_all_lists_every_lazy_export() -> None:
    assert set(fgx.__all__) == {"__version__", *fgx._EXPORTS}


@pytest.mark.parametrize("name", sorted(set(fgx.__all__) - {"__version__"}))
def test_every_public_name_resolves(name: str) -> None:
    value = getattr(fgx, name)
    assert value is getattr(__import__(fgx._EXPORTS[name], fromlist=[name]), name)


def test_public_names_appear_in_dir() -> None:
    assert {"ExplanationGridPlot", "set_seed", "DatasetPipeline"} <= set(dir(fgx))


def test_import_fgx_does_not_import_matplotlib() -> None:
    code = "import sys, fgx; print('matplotlib' in sys.modules)"
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert output == "False"


def test_unknown_name_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'not_a_name'"):
        _ = fgx.not_a_name
