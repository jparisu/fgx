"""The ``fgx trim-borders`` command: crop the white margin around an image."""

from __future__ import annotations

import argparse
from pathlib import Path

from fgx._commanding._shared import PILLOW_HINT, channel_value, report_error
from fgx.utilizing.imaging import trim_white_borders

DESCRIPTION = (
    "Trim the uniform white border from around the content of an image. Needs Pillow: "
    f"{PILLOW_HINT}"
)
"""Description of the command."""


def add_trim_borders_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments of the trim-borders command to a parser.

    Args:
        parser: The ``fgx trim-borders`` or ``fgx-trim-borders`` parser.
    """
    parser.add_argument("input", type=Path, help="path to the input image")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "-o",
        "--output",
        type=Path,
        metavar="PATH",
        help="where to write the trimmed image (default: <input>_trimmed<ext>)",
    )
    destination.add_argument(
        "--in-place", action="store_true", help="overwrite the input file with the trimmed image"
    )
    parser.add_argument(
        "-t",
        "--tolerance",
        type=channel_value,
        default=0,
        metavar="N",
        help="treat pixels within N (0-255) of the background as blank, so near-white "
        "borders are trimmed too (default: 0, exact white only)",
    )
    parser.add_argument(
        "-b",
        "--background",
        type=channel_value,
        default=255,
        metavar="N",
        help="grayscale value (0-255) considered blank (default: 255, white)",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="do not print the summary line")


def run_trim_borders(args: argparse.Namespace, prog: str = "fgx trim-borders") -> int:
    """Trim the image named by parsed arguments and print a summary.

    Args:
        args: Arguments added by :func:`add_trim_borders_arguments`.
        prog: Program name used in messages.

    Returns:
        ``0`` on success, ``1`` when the input is missing, Pillow is not
        installed or the image cannot be read or written.
    """
    input_path: Path = args.input
    if not input_path.is_file():
        return report_error(prog, f"input file not found: {input_path}")
    output_path = input_path if args.in_place else args.output or _default_output(input_path)
    try:
        trimmed = trim_white_borders(
            input_path, tolerance=args.tolerance, background=args.background
        )
        from PIL import Image

        with Image.open(input_path) as original:  # reads the header only
            original_size = original.size
        output_path.parent.mkdir(parents=True, exist_ok=True)
        trimmed.save(output_path)
    except ModuleNotFoundError:
        return report_error(prog, f"trimming images needs Pillow: {PILLOW_HINT}")
    except (OSError, ValueError) as error:
        return report_error(prog, error)
    if not args.quiet:
        print(_summary(input_path, output_path, original_size, trimmed.size))
    return 0


def _default_output(input_path: Path) -> Path:
    """Return the default trimmed-image path beside the input file."""
    return input_path.with_name(f"{input_path.stem}_trimmed{input_path.suffix}")


def _summary(
    input_path: Path,
    output_path: Path,
    original_size: tuple[int, int],
    trimmed_size: tuple[int, int],
) -> str:
    """Return a one-line summary of the crop."""
    width, height = original_size
    new_width, new_height = trimmed_size
    if trimmed_size == original_size:
        return (
            f"No white border found in '{input_path}' ({width}x{height}); "
            f"wrote an unchanged copy to '{output_path}'."
        )
    return (
        f"Trimmed '{input_path}' ({width}x{height}) -> '{output_path}' "
        f"({new_width}x{new_height}); removed {width - new_width} px horizontally, "
        f"{height - new_height} px vertically."
    )
