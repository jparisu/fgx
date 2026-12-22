"""Package-private helpers of :mod:`fgx._commanding`: argument types and messages."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

PLOTLY_HINT = 'pip install "fgx[plotly] @ git+https://github.com/jparisu/fgx.git"'
"""Command that installs the optional plotly backend (fgx is installed from GitHub)."""

PILLOW_HINT = 'pip install "fgx[image] @ git+https://github.com/jparisu/fgx.git"'
"""Command that installs Pillow, the optional image dependency."""


def report_error(prog: str, message: object) -> int:
    """Print ``<prog>: error: <message>`` on standard error.

    Args:
        prog: Program name, for example ``"fgx plot"``.
        message: The error or its text.

    Returns:
        The exit code of a failed command, ``1``.
    """
    print(f"{prog}: error: {message}", file=sys.stderr)
    return 1


def optional_count(text: str) -> int | None:
    """Argparse type of a row count: a whole number, or ``all`` / ``none`` for no limit.

    Args:
        text: The argument.

    Returns:
        The number, or ``None`` for no limit.

    Raises:
        argparse.ArgumentTypeError: If the text is neither.
    """
    if text.strip().lower() in ("all", "none", "null"):
        return None
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a whole number or 'all', got {text!r}"
        ) from None


def column_period(text: str) -> tuple[str, float]:
    """Argparse type of a cyclic column: ``COLUMN=PERIOD``.

    Args:
        text: The argument, for example ``mnth=12``.

    Returns:
        ``(column, period)``.

    Raises:
        argparse.ArgumentTypeError: If the text has no ``=`` or the period is not a number.
    """
    column, separator, period = text.rpartition("=")
    if not separator or not column:
        raise argparse.ArgumentTypeError(f"expected COLUMN=PERIOD, got {text!r}")
    try:
        return column, float(period)
    except ValueError:
        raise argparse.ArgumentTypeError(f"the period of {column!r} must be a number") from None


def parameter(text: str) -> tuple[str, Any]:
    """Argparse type of a model hyperparameter: ``NAME=VALUE``.

    The value is read as JSON (``200``, ``0.5``, ``true``, ``null``,
    ``[64, 32]``, ``"text"``); a value that is not JSON stays text, so
    ``max_features=sqrt`` works without quotes.

    Args:
        text: The argument.

    Returns:
        ``(name, value)``.

    Raises:
        argparse.ArgumentTypeError: If the text has no ``=``.
    """
    name, separator, value = text.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def channel_value(text: str) -> int:
    """Argparse type of an 8-bit channel value in ``[0, 255]``.

    Args:
        text: The argument.

    Returns:
        The value.

    Raises:
        argparse.ArgumentTypeError: If the text is not an integer in ``[0, 255]``.
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if not 0 <= value <= 255:
        raise argparse.ArgumentTypeError(f"must be in [0, 255], got {value}")
    return value
