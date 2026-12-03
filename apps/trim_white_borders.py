#!/usr/bin/env python3
"""Trim the uniform white border from around the content of an image.

Removes every fully-white row and column along the edges of the picture until a
row or column that contains real content is reached, then writes the cropped
result to a new file (or overwrites the input with --in-place).

Requires the optional Pillow dependency (the ``image`` extra):
    pip install "fgx[image]"

Usage:
    python apps/trim_white_borders.py INPUT [-o OUTPUT | --in-place]
                                      [-t TOLERANCE] [-b BACKGROUND] [-q]
"""
# The fgx import below intentionally follows the sys.path bootstrap so the script
# can run directly from a checkout without installation; E402 is expected here.
# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── make local src importable when running without installation ───────────────
for _candidate in [
    Path(__file__).parent.parent / "src",
    Path(__file__).parent / "src",
]:
    _resolved = _candidate.resolve()
    if _resolved.exists() and (_resolved / "fgx").exists():
        if str(_resolved) not in sys.path:
            sys.path.insert(0, str(_resolved))
        break

from fgx.utilizing.imaging import trim_white_borders


def _channel_value(raw: str) -> int:
    """Argparse type for an 8-bit channel value in ``[0, 255]``."""
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from None
    if not 0 <= value <= 255:
        raise argparse.ArgumentTypeError(f"must be in [0, 255], got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="fgx-trim-borders",
        description="Trim the uniform white border from around the content of an image.",
    )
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
        "--in-place",
        action="store_true",
        help="overwrite the input file with the trimmed image",
    )

    parser.add_argument(
        "-t",
        "--tolerance",
        type=_channel_value,
        default=0,
        metavar="N",
        help="treat pixels within N (0-255) of the background as blank, so"
        " near-white borders are trimmed too (default: 0, exact white only)",
    )
    parser.add_argument(
        "-b",
        "--background",
        type=_channel_value,
        default=255,
        metavar="N",
        help="grayscale value (0-255) considered blank (default: 255, white)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="do not print the summary line",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the trim-white-borders command-line entrypoint."""
    args = build_parser().parse_args(argv)

    input_path: Path = args.input
    if not input_path.is_file():
        print(f"fgx-trim-borders: error: input file not found: {input_path}", file=sys.stderr)
        return 1

    if args.in_place:
        output_path = input_path
    else:
        output_path = args.output or _default_output(input_path)

    try:
        trimmed = trim_white_borders(
            input_path, tolerance=args.tolerance, background=args.background
        )
        # Reading only the header (no pixel decode) to report the original size.
        from PIL import Image

        with Image.open(input_path) as original:
            original_size = original.size
        output_path.parent.mkdir(parents=True, exist_ok=True)
        trimmed.save(output_path)
    except ModuleNotFoundError as exc:
        print(f"fgx-trim-borders: error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"fgx-trim-borders: error: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        _print_summary(input_path, output_path, original_size, trimmed.size)
    return 0


def _default_output(input_path: Path) -> Path:
    """Return the default trimmed-image path beside the input file."""
    return input_path.with_name(f"{input_path.stem}_trimmed{input_path.suffix}")


def _print_summary(
    input_path: Path,
    output_path: Path,
    original_size: tuple[int, int],
    trimmed_size: tuple[int, int],
) -> None:
    """Print a one-line human-readable summary of the crop."""
    orig_w, orig_h = original_size
    new_w, new_h = trimmed_size
    if (new_w, new_h) == (orig_w, orig_h):
        print(
            f"No white border found in '{input_path}' "
            f"({orig_w}x{orig_h}); wrote an unchanged copy to '{output_path}'."
        )
        return
    print(
        f"Trimmed '{input_path}' ({orig_w}x{orig_h}) -> "
        f"'{output_path}' ({new_w}x{new_h}); "
        f"removed {orig_w - new_w} px horizontally, {orig_h - new_h} px vertically."
    )


if __name__ == "__main__":
    raise SystemExit(main())
