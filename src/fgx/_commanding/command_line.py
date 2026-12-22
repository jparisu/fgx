"""Entry points of the ``fgx`` and ``fgx-trim-borders`` commands.

``fgx plot`` trains a model and saves its explanations, ``fgx datasets`` lists
the bundled datasets and ``fgx trim-borders`` crops the white margin of an
image. ``python -m fgx`` runs the same command line.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from fgx._commanding.datasets_command import add_datasets_parser
from fgx._commanding.plot_command import add_plot_parser
from fgx._commanding.trim_borders_command import (
    DESCRIPTION,
    add_trim_borders_arguments,
    run_trim_borders,
)
from fgx._version import __version__


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of the ``fgx`` command and its subcommands.

    Returns:
        The parser; each subcommand stores its handler in ``handler``.
    """
    parser = argparse.ArgumentParser(
        prog="fgx",
        description="Distribution-aware feature response explanations (PDP, ICE, m-PDP and "
        "l-PDP) from the command line.",
        epilog="Run 'fgx COMMAND --help' for the options of a command.",
    )
    parser.add_argument("--version", action="version", version=f"fgx {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    add_plot_parser(subparsers)
    add_datasets_parser(subparsers)
    trim = subparsers.add_parser(
        "trim-borders",
        help="crop the white margin around an image",
        description=DESCRIPTION,
    )
    add_trim_borders_arguments(trim)
    trim.set_defaults(handler=run_trim_borders)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``fgx`` command.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The exit code: ``0`` on success, ``1`` when the command fails and ``2``
        for invalid arguments.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_request:
        return _exit_code(exit_request)
    return int(args.handler(args))


def trim_borders_main(argv: Sequence[str] | None = None) -> int:
    """Run the ``fgx-trim-borders`` command, the same as ``fgx trim-borders``.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The exit code: ``0`` on success, ``1`` when trimming fails and ``2``
        for invalid arguments.
    """
    parser = argparse.ArgumentParser(prog="fgx-trim-borders", description=DESCRIPTION)
    add_trim_borders_arguments(parser)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_request:
        return _exit_code(exit_request)
    return run_trim_borders(args, prog="fgx-trim-borders")


def _exit_code(exit_request: SystemExit) -> int:
    """Return the exit code of an argparse exit (help, version or invalid arguments)."""
    sys.stdout.flush()
    code = exit_request.code
    if code is None:
        return 0
    return code if isinstance(code, int) else 1
