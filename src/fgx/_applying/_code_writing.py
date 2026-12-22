"""Write the standalone Python script equivalent to an application run.

The script repeats the run step by step with the public fgx API and draws the
same figure: the same random generator, consumed in the same order, and the
same arguments (:func:`~fgx._applying._shared.builder_options`,
:func:`~fgx._applying._shared.pipeline_options`,
:func:`~fgx._applying._shared.plot_options` and
:func:`~fgx._applying._shared.export_options`).
"""

from __future__ import annotations

import json
import keyword
from collections.abc import Mapping
from typing import Any

from fgx._applying._shared import (
    KERNELS,
    RunPlan,
    TablePlan,
    builder_options,
    export_options,
    pipeline_options,
    plot_options,
)

_INDENT = "    "


def application_code(plan: RunPlan) -> str:
    """Return a script that repeats a run with the public fgx API.

    Args:
        plan: The resolved run.

    Returns:
        The Python source, ending with a newline.
    """
    sections = [
        _header(plan),
        _imports(plan),
        ["", f"rng = RandomGenerator({plan.seed})  # every random step draws from it, in order"],
        _data_lines(plan.table),
        _model_lines(plan),
        _explained_rows_lines(plan),
        _plot_lines(plan),
    ]
    return "\n".join(line for section in sections for line in section) + "\n"


def literal(value: Any) -> str:
    """Return Python source that evaluates to ``value``.

    Args:
        value: ``None``, a boolean, a number, a string, a class (written by
            its name, which the script imports), or a list, tuple or mapping of
            those.

    Returns:
        The source text, with double-quoted strings.
    """
    if isinstance(value, type):
        return value.__name__
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, Mapping):
        items = ", ".join(f"{literal(key)}: {literal(item)}" for key, item in value.items())
        return "{" + items + "}"
    if isinstance(value, tuple):
        items = ", ".join(literal(item) for item in value)
        return f"({items},)" if len(value) == 1 else f"({items})"
    if isinstance(value, list):
        return "[" + ", ".join(literal(item) for item in value) + "]"
    return repr(value)


def _header(plan: RunPlan) -> list[str]:
    """Return the module docstring of the script."""
    table = plan.table
    source = _docstring_text(table.dataset if table.dataset is not None else table.table_path)
    target = _docstring_text(repr(table.target))
    lines = [
        f'"""Explain the {table.problem_type} model of {target} in {source} with fgx.',
        "",
        "Written by the fgx web app or command line; it repeats the same run and draws",
        f"the same figure, {_docstring_text(plan.figure_path)}. Run it where fgx is installed:",
        "",
        "    python this_script.py",
    ]
    if table.dataset is None:
        path = _docstring_text(table.table_path)
        lines += ["", f"It reads {path}: put the file there or change its path."]
    return [*lines, '"""', ""]


def _docstring_text(value: str) -> str:
    """Return ``value`` with its backslashes and quotes escaped for the script docstring."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _imports(plan: RunPlan) -> list[str]:
    """Return the import lines the script needs."""
    table = plan.table
    names = {
        "DatasetPipeline",
        "ExplanationGridPlot",
        "RandomGenerator",
        "SklearnModelBuilder",
    }
    if plan.kernel != "gaussian":
        names.add(KERNELS[plan.kernel].__name__)
    kind = "Classification" if table.problem_type == "classification" else "Regression"
    names.add(f"{kind}DatasetAsset")
    if plan.explain_rows is not None:
        names.add(f"{kind}BaseConfiguration")
    if table.dataset is not None:
        names.add("load_dataset")
    lines = ["from pathlib import Path", ""]
    if table.sample_rows is not None or plan.explain_rows is not None:
        lines += ["import numpy as np", ""]
    ordered = sorted(names, key=lambda name: (name[0].islower(), name))
    lines += ["from fgx import (", *[f"{_INDENT}{name}," for name in ordered], ")"]
    if table.dataset is None:
        lines.append("from fgx._applying import read_table")
    return lines


def _data_lines(table: TablePlan) -> list[str]:
    """Return the lines that load, clean and sample the table and build the asset."""
    if table.dataset is not None:
        rng = ", rng=rng" if table.dataset_takes_rng else ""
        lines = [
            "",
            "# Data: the bundled dataset as one table, target column included",
            f"frame = load_dataset({literal(table.dataset)}{rng}).full_dataframe()",
        ]
    else:
        lines = [
            "",
            "# Data: the table, read as the fgx web app and command line read it",
            f"path = Path({literal(table.table_path)})",
            "frame = read_table(path.read_bytes(), path.name)",
        ]
    target = literal(table.target)
    if table.drop_columns:
        lines.append(f"frame = frame.drop(columns={literal(list(table.drop_columns))})")
    if table.drops_missing_target:
        lines.append(f"frame = frame.dropna(subset=[{target}]).reset_index(drop=True)")
    if table.sample_rows is not None:
        lines += [
            f"rows = np.sort(rng.permutation(len(frame))[:{table.sample_rows}])  # random sample",
            "frame = frame.iloc[rows].reset_index(drop=True)",
        ]
    if table.integer_target:
        lines.append(f'frame[{target}] = frame[{target}].astype("int64")  # whole-number classes')
    return [*lines, *_asset_lines(table)]


def _asset_lines(table: TablePlan) -> list[str]:
    """Return the line that builds the dataset asset."""
    kind = "Classification" if table.problem_type == "classification" else "Regression"
    arguments = ["frame", literal(table.target), f"dataset_name={literal(table.dataset_name)}"]
    if table.class_names is not None:
        arguments.append(f"class_names={literal(list(table.class_names))}")
    return _call(f"asset = {kind}DatasetAsset.from_dataframe", arguments)


def _model_lines(plan: RunPlan) -> list[str]:
    """Return the lines that build, fit and score the model."""
    builder = [literal(plan.model), literal(plan.table.problem_type), "rng=rng"]
    builder += _keywords(builder_options(plan.table, plan.scale_numeric, plan.model_parameters))
    pipeline = ["asset", "builder", *_keywords(pipeline_options(plan.test_size, plan.missing))]
    pipeline.append("rng=rng")
    metric = "accuracy" if plan.table.problem_type == "classification" else "R2"
    return [
        "",
        "# Model: trained on the train rows, scored on the held-out test rows",
        *_call("builder = SklearnModelBuilder.from_preset", builder),
        *_call("pipeline = DatasetPipeline", pipeline, suffix=".fit()"),
        f'print("Test {metric}:", pipeline.test_score())',
    ]


def _explained_rows_lines(plan: RunPlan) -> list[str]:
    """Return the lines that select the rows the explanations average over."""
    rows = "all rows" if plan.explain_split == "all" else f"the {plan.explain_split} rows"
    lines = [
        "",
        f"# Rows to explain: {rows}",
        f"base = pipeline.base_configuration({literal(plan.explain_split)})",
    ]
    if plan.explain_rows is None:
        return lines
    lines += [
        f"rows = np.sort(rng.permutation(len(base.dataset))[:{plan.explain_rows}])  # sample",
        "data = base.dataset.iloc[rows].reset_index(drop=True)",
    ]
    if plan.table.problem_type == "classification":
        lines.append(
            "base = ClassificationBaseConfiguration("
            "pipeline.predict_callable(), data, class_names=base.classes())"
        )
    else:
        lines.append("base = RegressionBaseConfiguration(pipeline.predict_callable(), data)")
    return lines


def _plot_lines(plan: RunPlan) -> list[str]:
    """Return the lines that draw the explanations and write the figure."""
    arguments = ["base", literal(list(plan.features)), *_keywords(plot_options(plan))]
    export = [literal(plan.format), *_keywords(export_options(plan))]
    return [
        "",
        "# Explanations: one column per feature, one row per technique",
        *_call("plot = ExplanationGridPlot.from_default", arguments),
        f"Path({literal(plan.figure_path)}).write_bytes(plot.to_bytes({', '.join(export)}))",
        f'print("Saved", {literal(plan.figure_path)})',
    ]


def _keywords(options: Mapping[str, Any]) -> list[str]:
    """Return ``name=value`` source for each option (``**{...}`` for non-identifiers)."""
    plain = {
        name: value
        for name, value in options.items()
        if name.isidentifier() and not keyword.iskeyword(name)
    }
    other = {name: value for name, value in options.items() if name not in plain}
    arguments = [f"{name}={literal(value)}" for name, value in plain.items()]
    if other:
        arguments.append(f"**{literal(other)}")
    return arguments


def _call(prefix: str, arguments: list[str], suffix: str = "") -> list[str]:
    """Return a call on one line when it fits in 99 characters, else one argument per line."""
    single = f"{prefix}({', '.join(arguments)}){suffix}"
    if len(single) <= 99:
        return [single]
    return [f"{prefix}(", *[f"{_INDENT}{argument}," for argument in arguments], f"){suffix}"]
