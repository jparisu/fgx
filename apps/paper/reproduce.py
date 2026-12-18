#!/usr/bin/env python3
"""Reproduce the figures of the paper as PNG files.

Run from the repository root, with fgx installed (``pip install -e .``)::

    python apps/paper/reproduce.py --output-dir paper_figures
    python apps/paper/reproduce.py --figures lpdp penguins
    python apps/paper/reproduce.py --fast

Without ``--fast`` the figures use the data, models and values of the
published figures. ``--fast`` uses smaller samples, coarser grids and fixed
model hyperparameters, for a quick preview.
"""

# The apps.paper imports follow the sys.path bootstrap that lets this file run
# as a script from a checkout; E402 is expected here.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

_REPOSITORY = Path(__file__).resolve().parents[2]
if str(_REPOSITORY) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from apps.paper.figures import make_figure
from apps.paper.settings import DEFAULT_OUTPUT_DIR, FIGURE_NAMES, SEED


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser.

    Returns:
        The parser of ``--output-dir``, ``--figures``, ``--fast`` and ``--seed``.
    """
    parser = argparse.ArgumentParser(
        prog="python apps/paper/reproduce.py",
        description="Reproduce the figures of the paper as PNG files.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory of the PNG files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=FIGURE_NAMES,
        default=list(FIGURE_NAMES),
        metavar="NAME",
        help=f"figures to draw (default: all): {', '.join(FIGURE_NAMES)}",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="smaller samples, coarser grids and fixed model hyperparameters (a preview)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"seed of every random draw (default: {SEED}, the published figures)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Draw the requested figures and report the time of each one.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Returns:
        The exit code, ``0``.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="  %(message)s", stream=sys.stdout)
    output_dir = Path(args.output_dir)
    mode = "fast preview" if args.fast else "published values"
    print(f"Writing {len(args.figures)} figure(s) to {output_dir} ({mode}, seed {args.seed})")
    start = time.perf_counter()
    for name in args.figures:
        figure_start = time.perf_counter()
        figure = make_figure(name, output_dir, fast=args.fast, rng=args.seed)
        plt.close(figure)
        elapsed = time.perf_counter() - figure_start
        print(f"{name + '.png':<32} {elapsed:6.1f} s")
    print(f"{'total':<32} {time.perf_counter() - start:6.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
