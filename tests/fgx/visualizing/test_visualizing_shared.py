"""Unit tests for the package-private helpers of :mod:`fgx.visualizing`."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from fgx.visualizing._shared import (
    PLOTLY_INSTALL_HINT,
    as_float_array,
    finite_runs,
    require_kaleido,
    require_make_subplots,
    require_plotly,
)

NAN = float("nan")


def _hide(monkeypatch: pytest.MonkeyPatch, *modules: str) -> None:
    """Make ``import <module>`` fail for every name in ``modules``."""
    for name in modules:
        monkeypatch.setitem(sys.modules, name, None)


# ---------------------------------------------------------------------------
# require_plotly / require_make_subplots / require_kaleido
# ---------------------------------------------------------------------------


def test_install_hint_names_the_plotly_extra() -> None:
    assert (
        PLOTLY_INSTALL_HINT == 'pip install "fgx[plotly] @ git+https://github.com/jparisu/fgx.git"'
    )


def test_require_plotly_returns_graph_objects() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    assert require_plotly() is go


def test_require_plotly_module_builds_figures() -> None:
    pytest.importorskip("plotly")
    assert len(require_plotly().Figure().data) == 0


def test_require_plotly_is_repeatable() -> None:
    pytest.importorskip("plotly")
    assert require_plotly() is require_plotly()


def test_require_plotly_without_plotly_raises_with_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    _hide(monkeypatch, "plotly", "plotly.graph_objects")
    with pytest.raises(ImportError, match=r"fgx\[plotly\]"):
        require_plotly()


def test_require_make_subplots_returns_factory() -> None:
    subplots = pytest.importorskip("plotly.subplots")
    assert require_make_subplots() is subplots.make_subplots


def test_require_make_subplots_builds_a_grid() -> None:
    pytest.importorskip("plotly")
    figure = require_make_subplots()(rows=1, cols=2)
    assert figure.layout.xaxis2 is not None


def test_require_make_subplots_is_repeatable() -> None:
    pytest.importorskip("plotly")
    assert require_make_subplots() is require_make_subplots()


def test_require_make_subplots_without_plotly_raises_with_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _hide(monkeypatch, "plotly", "plotly.subplots")
    with pytest.raises(ImportError, match=r"fgx\[plotly\]"):
        require_make_subplots()


def test_require_kaleido_passes_when_installed() -> None:
    pytest.importorskip("kaleido")
    require_kaleido()


def test_require_kaleido_does_not_import_kaleido(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("kaleido")
    monkeypatch.delitem(sys.modules, "kaleido", raising=False)
    require_kaleido()
    assert "kaleido" not in sys.modules


def test_require_kaleido_hidden_module_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _hide(monkeypatch, "kaleido")
    with pytest.raises(ImportError, match="HTML and JSON export work without it"):
        require_kaleido()


def test_require_kaleido_missing_raises_with_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"fgx\[plotly\]"):
        require_kaleido()


# ---------------------------------------------------------------------------
# as_float_array
# ---------------------------------------------------------------------------


def test_as_float_array_converts_list() -> None:
    np.testing.assert_array_equal(as_float_array([1, 2, 3]), np.array([1.0, 2.0, 3.0]))


def test_as_float_array_flattens_arrays() -> None:
    assert as_float_array(np.ones((2, 2))).shape == (4,)


def test_as_float_array_reads_none_as_nan() -> None:
    values = as_float_array([1.0, None, 3.0])  # type: ignore[list-item]
    assert np.isnan(values[1]) and values[2] == 3.0


def test_as_float_array_empty() -> None:
    assert as_float_array([]).size == 0


def test_as_float_array_non_numeric_raises() -> None:
    with pytest.raises(ValueError):
        as_float_array(["a", "b"])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# finite_runs
# ---------------------------------------------------------------------------


def test_finite_runs_single_run_when_all_finite() -> None:
    runs = finite_runs(np.arange(4.0))
    assert [run.tolist() for run in runs] == [[0, 1, 2, 3]]


def test_finite_runs_splits_on_any_array() -> None:
    x = np.arange(6.0)
    y = np.array([0.0, 1.0, NAN, 3.0, 4.0, 5.0])
    z = np.array([0.0, 1.0, 2.0, 3.0, np.inf, 5.0])
    assert [run.tolist() for run in finite_runs(x, y, z, min_size=1)] == [[0, 1], [3], [5]]


def test_finite_runs_drops_short_runs() -> None:
    y = np.array([0.0, NAN, 2.0, 3.0, NAN, 5.0])
    assert [run.tolist() for run in finite_runs(y)] == [[2, 3]]


def test_finite_runs_all_nan_is_empty() -> None:
    assert finite_runs(np.full(3, NAN), min_size=1) == []


def test_finite_runs_without_arrays_raises() -> None:
    with pytest.raises(ValueError):
        finite_runs()


def test_finite_runs_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        finite_runs(np.zeros(3), np.zeros(4))
