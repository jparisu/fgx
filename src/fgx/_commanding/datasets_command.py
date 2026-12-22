"""The ``fgx datasets`` command: list the bundled datasets and their credits."""

from __future__ import annotations

import argparse
from typing import Any

from fgx.datasetting import dataset_metadata, dataset_names


def add_datasets_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Add the ``datasets`` subcommand to the ``fgx`` parser.

    Args:
        subparsers: The subparsers action of the ``fgx`` parser.

    Returns:
        The ``datasets`` parser.
    """
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "datasets",
        help="list the bundled datasets",
        description="List the datasets that ship with fgx, with their task, default target "
        "and license. Show their credit when you publish a figure made from them.",
    )
    parser.add_argument(
        "--credits",
        choices=dataset_names(),
        metavar="NAME",
        help="print the description and the full credit of one dataset",
    )
    parser.set_defaults(handler=run_datasets)
    return parser


def run_datasets(args: argparse.Namespace) -> int:
    """Run ``fgx datasets`` with parsed arguments.

    Args:
        args: The parsed arguments of the ``datasets`` parser.

    Returns:
        ``0``.
    """
    name: str | None = args.credits
    if name is not None:
        metadata = dataset_metadata(name)
        print(f"{name}: {metadata.task}, target {metadata.target!r}")
        print()
        print(metadata.description)
        print()
        print(metadata.credit())
        return 0
    print(datasets_table())
    print()
    print("Use one with: fgx plot --dataset NAME. Credits: fgx datasets --credits NAME")
    return 0


def datasets_table() -> str:
    """Return the table of the bundled datasets.

    Returns:
        One line per dataset with its name, task, default target and license,
        under a header line.
    """
    rows = [("name", "task", "target", "license")]
    for name in dataset_names():
        metadata = dataset_metadata(name)
        rows.append((name, metadata.task, metadata.target, metadata.license or "-"))
    widths = [max(len(row[column]) for row in rows) for column in range(3)]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row[:3], widths, strict=True))
        + "  "
        + row[3]
        for row in rows
    )
