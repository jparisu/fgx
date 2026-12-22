"""Unit tests for the script writer of fgx._applying."""

from __future__ import annotations

import ast
import warnings
from collections.abc import Callable
from types import MappingProxyType

import pytest

from fgx._applying import _shared
from fgx._applying._code_writing import application_code, literal

TablePlanFactory = Callable[..., _shared.TablePlan]
RunPlanFactory = Callable[..., _shared.RunPlan]


@pytest.mark.parametrize(
    "value",
    [None, True, 3, 0.1, "temp", 'Málaga "quoted"', [1, "a"], (64, 32), (8,), {"a": [1.5]}],
)
def test_literal_evaluates_back_to_the_value(value: object) -> None:
    assert ast.literal_eval(literal(value)) == value


def test_literal_of_a_mapping_proxy_and_an_empty_tuple_edge_case() -> None:
    assert ast.literal_eval(literal(MappingProxyType({"x": ()}))) == {"x": ()}
    assert literal(object.__new__(type("Thing", (), {"__repr__": lambda self: "Thing()"}))) == (
        "Thing()"
    )


def test_application_code_of_a_bundled_dataset_is_valid_python(run_plan: RunPlanFactory) -> None:
    code = application_code(run_plan())

    ast.parse(code)
    assert 'frame = load_dataset("bike_sharing").full_dataframe()' in code
    assert "RegressionDatasetAsset.from_dataframe" in code
    assert 'categorical_features=["yr"]' in code
    assert 'cyclic_features={"mnth": 12.0}' in code
    assert 'Path("figure.png").write_bytes(plot.to_bytes("png", dpi=110))' in code
    assert "import numpy" not in code
    assert "read_table" not in code


def test_application_code_of_an_upload_with_samples(
    run_plan: RunPlanFactory, table_plan: TablePlanFactory
) -> None:
    table = table_plan(
        dataset=None,
        table_path="shapes data.csv",
        drop_columns=("id",),
        target="label",
        drops_missing_target=True,
        sample_rows=100,
        integer_target=True,
        problem_type="classification",
        dataset_name="shapes data",
    )
    code = application_code(
        run_plan(table=table, explain_rows=20, class_name="1", format="html", features=("temp",))
    )

    ast.parse(code)
    assert 'path = Path("shapes data.csv")' in code
    assert "from fgx._applying import read_table" in code
    assert 'frame = frame.drop(columns=["id"])' in code
    assert 'frame = frame.dropna(subset=["label"])' in code
    assert "rng.permutation(len(frame))[:100]" in code
    assert 'frame["label"] = frame["label"].astype("int64")' in code
    assert "ClassificationBaseConfiguration(" in code
    assert 'class_selector="1"' in code
    assert 'backend="plotly"' in code
    assert 'plot.to_bytes("html", backend="plotly")' in code
    assert "import numpy as np" in code


def test_application_code_writes_non_identifier_parameters_edge_case(
    run_plan: RunPlanFactory,
) -> None:
    code = application_code(run_plan(model_parameters={"n_estimators": 5, "odd-name": 1}))

    ast.parse(code)
    assert "n_estimators=5" in code
    assert '**{"odd-name": 1}' in code


def _parse_strictly(code: str) -> ast.Module:
    """Parse a script, failing on SyntaxWarning (an invalid escape sequence)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        return ast.parse(code)


@pytest.mark.parametrize(
    ("table_path", "figure_path"),
    [
        (r"C:\Users\me\data.csv", r"C:\Users\me\figures\fig.png"),
        (r"data\x.csv", r"out\N{x}\new.png"),
        ('my """quoted""" data.csv', 'figure "1".png'),
    ],
)
def test_application_code_of_windows_paths_and_quotes_is_valid_python(
    run_plan: RunPlanFactory, table_plan: TablePlanFactory, table_path: str, figure_path: str
) -> None:
    table = table_plan(dataset=None, table_path=table_path, dataset_name="data")

    code = application_code(run_plan(table=table, figure_path=figure_path))

    docstring = ast.get_docstring(_parse_strictly(code))
    assert docstring is not None
    assert f"in {table_path} with fgx." in docstring
    assert f"the same figure, {figure_path}." in docstring
    assert f"It reads {table_path}:" in docstring


def test_application_code_of_a_target_with_backslashes_edge_case(
    run_plan: RunPlanFactory, table_plan: TablePlanFactory
) -> None:
    table = table_plan(target='a\\b "c"')

    docstring = ast.get_docstring(_parse_strictly(application_code(run_plan(table=table))))

    assert docstring is not None
    assert repr('a\\b "c"') in docstring


def test_application_code_rejects_a_plan_of_another_type() -> None:
    with pytest.raises(AttributeError):
        application_code(object())  # type: ignore[arg-type]
