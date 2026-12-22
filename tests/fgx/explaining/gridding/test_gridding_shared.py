"""Unit tests for the package-private helpers of fgx.explaining.gridding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.explaining import _shared as _root
from fgx.explaining.gridding import _shared


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"\texttt{a_b}", r"$\mathtt{a\_b}$"),
        (r"$\textbf{x}_1$", r"$\mathbf{x}_1$"),
        (r"\textit{two words}", r"$\mathit{two\ words}$"),
        (r"\textsf{l-PDP}", r"$\mathsf{l\text{-}PDP}$"),
    ],
)
def test_latex_text_to_mathtext_rewrites_font_commands(text: str, expected: str) -> None:
    assert _shared.latex_text_to_mathtext(text, "label") == expected


def test_latex_text_to_mathtext_keeps_plain_and_odd_dollar_text() -> None:
    assert _shared.latex_text_to_mathtext("plain_name", "label") == "plain_name"
    assert _shared.latex_text_to_mathtext(r"cost $ \texttt{x}", "label") == r"cost $ \texttt{x}"


def test_latex_text_to_mathtext_unclosed_command_raises() -> None:
    with pytest.raises(ValueError, match="label"):
        _shared.latex_text_to_mathtext(r"\texttt{open", "label")


def test_resolve_axis_labels_and_feature_ticks() -> None:
    assert _shared.resolve_axis_labels(None) == {}
    assert _shared.resolve_axis_labels({"x": r"\texttt{x}"}) == {"x": r"$\mathtt{x}$"}
    assert _shared.resolve_feature_ticks({"m": {1: "Jan"}}) == {"m": {1.0: "Jan"}}
    assert _shared.resolve_feature_ticks(None) == {}
    with pytest.raises(TypeError, match="axis_labels"):
        _shared.resolve_axis_labels({"x": 1})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="feature_ticks"):
        _shared.resolve_feature_ticks({"m": {True: "yes"}})


@pytest.mark.parametrize(("index", "label"), [(0, "a)"), (2, "c)"), (25, "z)"), (26, "aa)")])
def test_panel_letter(index: int, label: str) -> None:
    assert _shared.panel_letter(index) == label


def test_panel_letter_after_two_letters() -> None:
    assert _shared.panel_letter(26 + 26 * 26) == "aaa)"


def test_validate_font_size() -> None:
    _shared.validate_font_size("size", None)
    _shared.validate_font_size("size", 9.5)
    with pytest.raises(ValueError, match="size"):
        _shared.validate_font_size("size", 0.0)


def test_resolve_panel_labels_and_column_titles() -> None:
    assert _shared.resolve_panel_labels(True) is True
    assert _shared.resolve_panel_labels(False) is False
    assert _shared.resolve_panel_labels(["(1)", r"\textbf{2}"]) == ["(1)", r"$\mathbf{2}$"]
    assert _shared.resolve_column_titles(None) is None
    assert _shared.resolve_column_titles(("A", "B")) == ["A", "B"]
    assert _shared.resolve_column_titles([]) == []
    with pytest.raises(TypeError, match="panel_labels"):
        _shared.resolve_panel_labels("ab")
    with pytest.raises(TypeError, match=r"column_titles\[1\]"):
        _shared.resolve_column_titles(["A", 2])  # type: ignore[list-item]


def test_resolve_legend_cell_and_index() -> None:
    assert _shared.resolve_legend_cell(None) is None
    assert _shared.resolve_legend_cell("auto") == (0, -1)
    assert _shared.resolve_legend_cell((0, -1)) == (0, -1)
    assert _shared.resolve_legend_cell([np.int64(1), 2]) == (1, 2)  # type: ignore[arg-type]
    assert _root.resolve_index(-1, 3, "col") == 2
    assert _root.resolve_index(0, 1, "col") == 0
    with pytest.raises(TypeError, match="legend_cell"):
        _shared.resolve_legend_cell((0, 1.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="col index 3"):
        _root.resolve_index(3, 3, "col")


def _context(features: list[str] | None = None) -> ExplanationContext:
    dataset = pd.DataFrame({"x": np.linspace(0.0, 1.0, 12), "g": ["a", "b", "c"] * 4})
    base = RegressionBaseConfiguration(
        model=lambda frame: frame["x"].to_numpy(float), dataset=dataset
    )
    configurations = [
        CategoricalFeatureConfiguration.from_default(dataset, feature)
        if feature == "g"
        else NumericalFeatureConfiguration.from_default(dataset, feature, grid_size=5)
        for feature in features or []
    ]
    return ExplanationContext(ExplanationConfiguration(base, configurations))


def test_normalize_contexts_by_dataset_and_feature() -> None:
    x, g = _context(["x"]), _context(["g"])
    assert _shared.normalize_contexts(x) == ({"dataset": {"x": x}}, ["x"])
    assert _shared.normalize_contexts([g, x]) == ({"dataset": {"g": g, "x": x}}, ["g", "x"])
    other = _context(["x"])
    contexts, features = _shared.normalize_contexts({"a": x, "b": [other]})
    assert contexts == {"a": {"x": x}, "b": {"x": other}}
    assert features == ["x"]


def test_normalize_contexts_orders_features_by_the_first_dataset_edge_case() -> None:
    x, g = _context(["x"]), _context(["g"])
    _, features = _shared.normalize_contexts({"a": [g, x], "b": [x, g]})
    assert features == ["g", "x"]


def test_normalize_contexts_rejects_invalid_sources() -> None:
    with pytest.raises(ValueError, match="empty"):
        _shared.normalize_contexts({})
    with pytest.raises(ValueError, match="no context"):
        _shared.normalize_contexts([])
    with pytest.raises(TypeError, match="ExplanationContext"):
        _shared.normalize_contexts(_context(["x"]).generate("uniform"))
    with pytest.raises(TypeError, match="ExplanationContext"):
        _shared.normalize_contexts({"a": ["x"]})
    with pytest.raises(ValueError, match="exactly one feature"):
        _shared.normalize_contexts(_context())
    with pytest.raises(ValueError, match="twice"):
        _shared.normalize_contexts([_context(["x"]), _context(["x"])])
    with pytest.raises(ValueError, match="same features"):
        _shared.normalize_contexts({"a": _context(["x"]), "b": _context(["g"])})


# ---------------------------------------------------------------------------
# Rows of techniques and the binding of rows and columns
# ---------------------------------------------------------------------------


def test_technique_rows_wrap_plain_entries_in_rows_of_one() -> None:
    assert _shared.technique_rows("PDP") == [["PDP"]]
    assert _shared.technique_rows(("PDP", {"linewidth": 1.0})) == [[("PDP", {"linewidth": 1.0})]]
    assert _shared.technique_rows(["raw", "PDP"]) == [["raw"], ["PDP"]]


def test_technique_rows_keep_lists_as_rows() -> None:
    rows = _shared.technique_rows([["ICE", "PDP"], "raw", [("l-ICE", {"alpha": 0.2}), "l-PDP"]])
    assert rows == [["ICE", "PDP"], ["raw"], [("l-ICE", {"alpha": 0.2}), "l-PDP"]]


def test_technique_rows_reject_empty_rows_edge_case() -> None:
    with pytest.raises(ValueError, match="empty"):
        _shared.technique_rows([])
    with pytest.raises(ValueError, match="empty row"):
        _shared.technique_rows([["PDP"], []])


def test_technique_rows_reject_other_types() -> None:
    with pytest.raises(TypeError):
        _shared.technique_rows(3)


def _entries() -> dict[str, list[object]]:
    return {"technique": [0, 1], "feature": ["x1", "x2", "x3"], "dataset": ["data"]}


def _labels() -> dict[str, list[str]]:
    return {"technique": ["ICE + PDP", "l-PDP"], "feature": ["x1", "x2", "x3"], "dataset": ["data"]}


def test_bind_resolves_the_coordinate_of_every_cell() -> None:
    binding = _shared.bind("technique", "feature", _entries(), _labels())
    assert (binding.rows(), binding.cols()) == (2, 3)
    assert binding.row_labels() == ["ICE + PDP", "l-PDP"]
    assert binding.coordinate(1, 2) == _shared.Coordinate(technique=1, feature="x3", dataset="data")


def test_bind_swaps_rows_and_columns() -> None:
    binding = _shared.bind("feature", "technique", _entries(), _labels())
    assert (binding.rows(), binding.cols()) == (3, 2)
    assert binding.coordinate(0, 1).technique == 1


def test_bind_needs_a_single_value_in_the_third_kind_edge_case() -> None:
    entries = {**_entries(), "dataset": ["a", "b"]}
    with pytest.raises(ValueError, match="multiple values"):
        _shared.bind("technique", "feature", entries, _labels())


def test_bind_rejects_the_same_kind_twice() -> None:
    with pytest.raises(ValueError, match="different kinds"):
        _shared.bind("feature", "feature", _entries(), _labels())
