"""The ``fgx plot`` command: train a model, explain it and save the figure."""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

from fgx.applying import (
    ApplicationConfiguration,
    ApplicationResult,
    read_table,
    run_application,
)
from fgx.commanding._shared import (
    PLOTLY_HINT,
    column_period,
    optional_count,
    parameter,
    report_error,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import MODEL_PRESETS, dataset_names

PROG = "fgx plot"

_SUFFIX_FORMATS = {".png": "png", ".svg": "svg", ".pdf": "pdf", ".html": "html"}
_SCALE_CHOICES = {"auto": None, "yes": True, "no": False}
_TASKS = ("auto", "regression", "classification")
_CONFIGURATION_KEYS = frozenset(item.name for item in fields(ApplicationConfiguration))

_EXAMPLES = """examples:
  fgx plot                                   bike sharing, temp/hum/mnth, PNG
  fgx plot --dataset penguins --output penguins.svg
  fgx plot --features temp hum --kernel epanechnikov --bandwidth-factor 1.5
  fgx plot --csv data.csv --target price --model gradient_boosting --param max_depth=4
  fgx plot --print-code --quiet > script.py  the equivalent Python script
"""


def add_plot_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Add the ``plot`` subcommand to the ``fgx`` parser.

    Every option defaults to the :class:`~fgx.applying.ApplicationConfiguration`
    default, so only the options given on the command line reach it.

    Args:
        subparsers: The subparsers action of the ``fgx`` parser.

    Returns:
        The ``plot`` parser.
    """
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "plot",
        help="train a model, explain it and save the figure",
        description="Train a model on a bundled dataset or a CSV file, explain it with PDP, "
        "m-PDP and l-PDP and save the figure. Options left out take the defaults of the web app.",
        epilog=_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        argument_default=argparse.SUPPRESS,
    )
    _add_data_arguments(parser)
    _add_model_arguments(parser)
    _add_explanation_arguments(parser)
    _add_output_arguments(parser)
    parser.set_defaults(handler=run_plot)
    return parser


def _add_data_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that choose and prepare the data."""
    group = parser.add_argument_group("data")
    source = group.add_mutually_exclusive_group()
    source.add_argument(
        "--dataset",
        choices=dataset_names(),
        metavar="NAME",
        help="bundled dataset (default: bike_sharing; see fgx datasets)",
    )
    source.add_argument(
        "--csv", type=Path, metavar="PATH", help="CSV or TSV file with a header row"
    )
    group.add_argument("--target", metavar="COLUMN", help="target column (required with --csv)")
    group.add_argument("--task", choices=_TASKS, help="default: auto, from the target column")
    group.add_argument(
        "--categorical",
        dest="categorical_features",
        nargs="*",
        metavar="COLUMN",
        help="every numeric column to treat as categorical (text columns always are); "
        "give no column to treat them all as numbers",
    )
    group.add_argument(
        "--cyclic",
        dest="cyclic_features",
        nargs="*",
        type=column_period,
        metavar="COLUMN=PERIOD",
        help="every cyclic column with its period, for example mnth=12",
    )
    group.add_argument(
        "--drop", dest="drop_columns", nargs="+", metavar="COLUMN", help="columns to remove"
    )
    group.add_argument(
        "--missing", choices=("impute", "drop"), help="missing feature values (default: impute)"
    )
    group.add_argument(
        "--max-rows",
        type=optional_count,
        metavar="N",
        help="random sample of N rows, or all (default: 2000)",
    )


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options of the model."""
    group = parser.add_argument_group("model")
    group.add_argument(
        "--model", choices=MODEL_PRESETS, help="model preset (default: random_forest)"
    )
    group.add_argument(
        "--param",
        dest="model_parameters",
        nargs="+",
        action="extend",
        type=parameter,
        metavar="NAME=VALUE",
        help="hyperparameter, value read as JSON: n_estimators=200, hidden_layer_sizes=[32,16]",
    )
    group.add_argument(
        "--scale-numeric",
        choices=tuple(_SCALE_CHOICES),
        help="standardize numeric columns (default: auto)",
    )
    group.add_argument(
        "--test-size", type=float, metavar="FRACTION", help="held-out rows (default: 0.3)"
    )
    group.add_argument(
        "--seed", type=int, metavar="N", help="seed of every random step (default: 0)"
    )


def _add_explanation_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options of the explanations."""
    group = parser.add_argument_group("explanations")
    group.add_argument(
        "--features", nargs="+", metavar="COLUMN", help="features to explain (default: up to 3)"
    )
    group.add_argument(
        "--techniques", nargs="+", metavar="NAME", help="for example PDP l-PDP m-PDP"
    )
    group.add_argument(
        "--explain-split", choices=("test", "train", "all"), help="rows to explain (default: test)"
    )
    group.add_argument(
        "--explain-rows",
        type=optional_count,
        metavar="N",
        help="random sample of N rows, or all (default: 300)",
    )
    group.add_argument(
        "--grid-size", type=int, metavar="N", help="grid values per feature (default: 50)"
    )
    group.add_argument(
        "--kernel",
        choices=NumericalFeatureConfiguration.KERNELS,
        help="l-PDP kernel (default: gaussian)",
    )
    group.add_argument(
        "--bandwidth-factor", type=float, metavar="X", help="times the Silverman width (default: 1)"
    )
    group.add_argument(
        "--smoothing",
        dest="categorical_smoothing",
        type=float,
        metavar="LAMBDA",
        help="categorical kernel smoothing (default: 0.1)",
    )
    group.add_argument(
        "--class-name", metavar="CLASS", help="class drawn by PDP, l-PDP, ... of a classifier"
    )
    group.add_argument(
        "--no-distribution",
        dest="distribution",
        action="store_const",
        const=False,
        help="leave out the distribution row",
    )


def _add_output_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options of the figure and of the printed text."""
    group = parser.add_argument_group("output")
    group.add_argument(
        "--output",
        type=Path,
        metavar="PATH",
        help="figure file; .png, .svg, .pdf, or .html for an interactive plotly figure "
        "(default: fgx-<data>.png)",
    )
    group.add_argument("--dpi", type=int, metavar="N", help="PNG resolution (default: 110)")
    group.add_argument("--width", type=float, metavar="INCHES", help="figure width")
    group.add_argument("--height", type=float, metavar="INCHES", help="figure height")
    group.add_argument(
        "--print-code", action="store_true", help="print the equivalent Python script"
    )
    group.add_argument(
        "--quiet", action="store_true", help="print nothing but errors (and the script)"
    )


def run_plot(args: argparse.Namespace) -> int:
    """Run ``fgx plot`` with parsed arguments.

    Args:
        args: The parsed arguments of the ``plot`` parser.

    Returns:
        ``0`` on success, ``1`` when the data, the settings or the output fail.
    """
    import matplotlib

    matplotlib.use("Agg")  # the command only writes files
    try:
        output = _output_path(args)
        table, table_path = _table(args)
        _check_empty_columns(table, args)
        configuration = configuration_from_arguments(args, _format(output))
        result = run_application(
            configuration, table, table_path=table_path, figure_path=str(output)
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(result.image)
    except (ValueError, TypeError, LookupError, ImportError, OSError) as error:
        return report_error(PROG, error)
    if not getattr(args, "quiet", False):
        _print_summary(result, output)
    if getattr(args, "print_code", False):
        print(result.python_code, end="")
    return 0


def configuration_from_arguments(
    args: argparse.Namespace, figure_format: str = "png"
) -> ApplicationConfiguration:
    """Return the configuration of the options given to ``fgx plot``.

    Args:
        args: The parsed arguments; options left out are absent.
        figure_format: Format of the figure, from the ``--output`` suffix.

    Returns:
        The configuration; options left out keep their defaults.

    Raises:
        TypeError: If a value has the wrong type.
        ValueError: If a value is invalid.
    """
    mapping: dict[str, Any] = {
        name: value for name, value in vars(args).items() if name in _CONFIGURATION_KEYS
    }
    if "cyclic_features" in mapping:
        mapping["cyclic_features"] = dict(mapping["cyclic_features"])
    if "model_parameters" in mapping:
        mapping["model_parameters"] = dict(mapping["model_parameters"])
    if "scale_numeric" in mapping:
        mapping["scale_numeric"] = _SCALE_CHOICES[mapping["scale_numeric"]]
    if getattr(args, "csv", None) is not None:
        mapping["dataset"] = None
    mapping["format"] = figure_format
    return ApplicationConfiguration.from_mapping(mapping)


def _output_path(args: argparse.Namespace) -> Path:
    """Return the figure path: ``--output`` or ``fgx-<data>.png``."""
    output: Path | None = getattr(args, "output", None)
    if output is not None:
        return output
    csv: Path | None = getattr(args, "csv", None)
    name = csv.stem if csv is not None else getattr(args, "dataset", "bike_sharing")
    return Path(f"fgx-{name}.png")


def _format(output: Path) -> str:
    """Return the figure format of an output path, from its suffix.

    Raises:
        ValueError: If the suffix is not supported.
        ImportError: If ``.html`` is requested without plotly.
    """
    figure_format = _SUFFIX_FORMATS.get(output.suffix.lower())
    if figure_format is None:
        raise ValueError(f"--output must end with .png, .svg, .pdf or .html; got {output}")
    if figure_format == "html" and importlib.util.find_spec("plotly") is None:
        raise ImportError(f"an .html figure needs the plotly backend: {PLOTLY_HINT}")
    return figure_format


def _table(args: argparse.Namespace) -> tuple[Any, str]:
    """Return the ``--csv`` table and its path, or ``(None, "data.csv")``."""
    csv: Path | None = getattr(args, "csv", None)
    if csv is None:
        return None, "data.csv"
    return read_table(csv.read_bytes(), csv.name), str(csv)


def _check_empty_columns(table: Any, args: argparse.Namespace) -> None:
    """Raise when a column of the ``--csv`` table has no value and is not dropped.

    Raises:
        ValueError: With the ``--drop`` option that removes the empty columns.
    """
    if table is None:
        return
    dropped = list(getattr(args, "drop_columns", ()))
    target = getattr(args, "target", None)
    kept = [name for name in table.columns if name not in dropped and name != target]
    empty = [str(name) for name in kept if table[name].isna().all()]
    if not empty:
        return
    option = "--drop " + " ".join(shlex.quote(name) for name in [*dropped, *empty])
    if len(empty) == 1:
        raise ValueError(f"column {empty[0]!r} has no value; drop it with {option}")
    raise ValueError(f"columns {empty} have no value; drop them with {option}")


def _print_summary(result: ApplicationResult, output: Path) -> None:
    """Print the model score, the sizes, the notes and the data credit."""
    if result.test_score is None:
        score = "no test rows"
    else:
        score = f"{result.metric_name} = {result.test_score:.3f} on the {result.n_test} test rows"
    print(f"Model: {result.model}, {result.problem_type} of {result.target!r}, {score}")
    print(f"Rows: {result.n_rows} used, {result.n_train} to train and {result.n_test} to test")
    print(f"Explained: {', '.join(result.features)}")
    for note in result.warnings:
        print(f"Note: {note}")
    if result.credit:
        print("Data credit:")
        for line in result.credit.splitlines():
            print(f"  {line}")
    print(f"Saved {output} ({result.elapsed_seconds:.1f} s)")
    sys.stdout.flush()
