"""Unit tests for the fgx plot command."""

from __future__ import annotations

import argparse
import ast
import warnings
from pathlib import Path

import pytest

from fgx._applying import ApplicationConfiguration
from fgx._commanding import build_parser, main
from fgx._commanding.plot_command import add_plot_parser, configuration_from_arguments, run_plot

FAST = ["--param", "n_estimators=10", "--grid-size", "8", "--explain-rows", "30", "--dpi", "30"]

CSV = "size;color;label\n" + "\n".join(
    f"{index / 10:.1f};{'red' if index % 3 else 'blue'};{'big' if index % 2 else 'small'}"
    for index in range(60)
)


@pytest.fixture(autouse=True)
def _close_figures():  # type: ignore[no-untyped-def]
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


def _plot_args(*argv: str) -> argparse.Namespace:
    return build_parser().parse_args(["plot", *argv])


# ---------------------------------------------------------------------------
# fgx plot
# ---------------------------------------------------------------------------


def test_plot_saves_the_figure_and_prints_the_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "figures" / "bike.png"

    code = main(["plot", *FAST, "--features", "temp", "mnth", "--output", str(output)])

    assert code == 0
    assert output.read_bytes().startswith(b"\x89PNG")
    printed = capsys.readouterr().out
    assert "Model: random_forest, regression of 'cnt', R2 = " in printed
    assert "Rows: 728 used, 509 to train and 219 to test" in printed
    assert "Explained: temp, mnth" in printed
    assert "Note: Explained a random sample of 30" in printed
    assert "Data credit:" in printed and "Fanaee-T" in printed
    assert f"Saved {output}" in printed


def test_plot_reads_a_csv_and_prints_the_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shapes.csv").write_text(CSV, encoding="utf-8")

    code = main(
        ["plot", "--csv", "shapes.csv", "--target", "label", *FAST, "--print-code", "--quiet"]
    )

    assert code == 0
    assert (tmp_path / "fgx-shapes.png").is_file()
    script = capsys.readouterr().out
    ast.parse(script)
    assert 'path = Path("shapes.csv")' in script
    assert 'Path("fgx-shapes.png")' in script


def test_plot_prints_a_valid_script_for_paths_with_backslashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A backslash is a file-name character on POSIX and a separator on Windows:
    # either way the paths reach the script docstring with \U and \x in them.
    csv = tmp_path / "data\\Users.csv"
    output = tmp_path / "out\\xfig.png"
    csv.parent.mkdir(parents=True, exist_ok=True)
    csv.write_text(CSV, encoding="utf-8")

    argv = ["plot", "--csv", str(csv), "--target", "label", "--output", str(output)]
    assert main([*argv, *FAST, "--print-code", "--quiet"]) == 0

    script = capsys.readouterr().out
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        docstring = ast.get_docstring(ast.parse(script))
    assert docstring is not None
    assert str(csv) in docstring and str(output) in docstring


def test_plot_suggests_dropping_empty_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    lines = CSV.splitlines()
    text = "\n".join(
        [f"{lines[0]};empty;id"] + [f"{line};;{index}" for index, line in enumerate(lines[1:])]
    )
    (tmp_path / "shapes.csv").write_text(text, encoding="utf-8")
    argv = ["plot", "--csv", "shapes.csv", "--target", "label", *FAST, "--quiet"]

    assert main([*argv, "--drop", "id"]) == 1
    error = capsys.readouterr().err
    assert error == ("fgx plot: error: column 'empty' has no value; drop it with --drop id empty\n")
    assert main([*argv, "--drop", "id", "empty"]) == 0


def test_plot_names_every_empty_column_edge_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    lines = CSV.splitlines()
    text = "\n".join([f"{lines[0]};a b;c"] + [f"{line};;" for line in lines[1:]])
    (tmp_path / "shapes.csv").write_text(text, encoding="utf-8")

    assert main(["plot", "--csv", "shapes.csv", "--target", "label", "--quiet"]) == 1
    error = capsys.readouterr().err
    assert "columns ['a b', 'c'] have no value; drop them with --drop 'a b' c" in error


def test_plot_prints_the_class_drawn(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "penguins.png"
    argv = ["plot", "--dataset", "penguins", "--features", "bill_length_mm", *FAST]

    assert main([*argv, "--techniques", "PDP", "--output", str(output)]) == 0
    assert "Note: Class drawn: 'Adelie' (the default class" in capsys.readouterr().out


def test_plot_svg_pdf_and_kernel_options(tmp_path: Path) -> None:
    for suffix in (".svg", ".pdf"):
        output = tmp_path / f"figure{suffix}"
        argv = ["plot", *FAST, "--features", "temp", "--kernel", "epanechnikov"]
        assert main([*argv, "--bandwidth-factor", "2", "--quiet", "--output", str(output)]) == 0
        assert output.stat().st_size > 0


def test_plot_without_test_rows_prints_no_score_edge_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "iris.png"
    argv = ["plot", "--dataset", "iris", "--test-size", "0", "--explain-split", "all"]

    assert main([*argv, *FAST, "--features", "petal width (cm)", "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    assert "no test rows" in printed
    assert "Data credit:" in printed


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--output", "figure.gif"], "must end with .png, .svg, .pdf or .html"),
        (["--csv", "missing.csv", "--target", "a"], "No such file"),
        (["--features", "nope"], "Unknown feature"),
        (["--param", "depth=3"], "does not accept"),
        (["--max-rows", "5"], "max_rows must be at least 10"),
        (["--csv", "shapes.csv"], "Choose the target column"),
    ],
)
def test_plot_reports_errors(
    argv: list[str],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shapes.csv").write_text(CSV, encoding="utf-8")

    assert main(["plot", *argv]) == 1
    error = capsys.readouterr().err
    assert error.startswith("fgx plot: error: ")
    assert message in error


def test_plot_html_needs_plotly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name, *args: None)

    assert main(["plot", "--output", str(tmp_path / "figure.html")]) == 1
    assert '"fgx[plotly] @ git+https://github.com/jparisu/fgx.git"' in capsys.readouterr().err


@pytest.mark.plotly
def test_plot_writes_an_interactive_html_figure(tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    output = tmp_path / "figure.html"

    assert main(["plot", *FAST, "--features", "temp", "--quiet", "--output", str(output)]) == 0
    assert b"<html" in output.read_bytes()[:500].lower()


# ---------------------------------------------------------------------------
# configuration_from_arguments, add_plot_parser and run_plot
# ---------------------------------------------------------------------------


def test_configuration_from_arguments_keeps_only_the_given_options() -> None:
    configuration = configuration_from_arguments(_plot_args("--dataset", "penguins"))

    assert configuration == ApplicationConfiguration(dataset="penguins")


def test_configuration_from_arguments_converts_every_option() -> None:
    args = _plot_args(
        "--csv",
        "data.csv",
        "--target",
        "y",
        "--task",
        "regression",
        "--features",
        "a",
        "b",
        "--categorical",
        "c",
        "--cyclic",
        "month=12",
        "hour=24",
        "--drop",
        "id",
        "--missing",
        "drop",
        "--max-rows",
        "all",
        "--explain-rows",
        "100",
        "--model",
        "mlp",
        "--param",
        "hidden_layer_sizes=[8,4]",
        "--param",
        "activation=tanh",
        "--scale-numeric",
        "no",
        "--techniques",
        "PDP",
        "--kernel",
        "uniform",
        "--bandwidth-factor",
        "0.5",
        "--smoothing",
        "0.2",
        "--no-distribution",
        "--seed",
        "3",
        "--width",
        "10",
        "--height",
        "5",
    )

    configuration = configuration_from_arguments(args, "svg")

    assert configuration.dataset is None
    assert (configuration.target, configuration.task) == ("y", "regression")
    assert configuration.features == ("a", "b")
    assert configuration.categorical_features == ("c",)
    assert dict(configuration.cyclic_features or {}) == {"month": 12.0, "hour": 24.0}
    assert configuration.drop_columns == ("id",)
    assert (configuration.max_rows, configuration.explain_rows) == (None, 100)
    assert dict(configuration.model_parameters) == {
        "hidden_layer_sizes": [8, 4],
        "activation": "tanh",
    }
    assert configuration.scale_numeric is False
    assert (configuration.kernel, configuration.bandwidth_factor) == ("uniform", 0.5)
    assert configuration.categorical_smoothing == 0.2
    assert configuration.distribution is False
    assert (configuration.seed, configuration.width, configuration.height) == (3, 10.0, 5.0)
    assert configuration.format == "svg"


def test_configuration_from_arguments_empty_categorical_list_edge_case() -> None:
    configuration = configuration_from_arguments(_plot_args("--categorical", "--cyclic"))

    assert configuration.categorical_features == ()
    assert configuration.cyclic_features == {}


def test_configuration_from_arguments_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="test_size"):
        configuration_from_arguments(_plot_args("--test-size", "1.5"))
    with pytest.raises(SystemExit):
        _plot_args("--cyclic", "month")


def test_add_plot_parser_sets_the_handler() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    plot = add_plot_parser(subparsers)

    assert plot.prog.endswith("plot")
    assert parser.parse_args(["plot"]).handler is run_plot
    assert "dataset" not in vars(parser.parse_args(["plot"]))  # options left out are absent


def test_run_plot_returns_one_on_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_plot(_plot_args("--features", "nope")) == 1
    assert "Unknown feature" in capsys.readouterr().err
