#!/usr/bin/env python3
"""Rebuild fgx's bike-sharing CSV file from the UCI ``day.csv`` file.

fgx ships ``src/fgx/datasetting/data/bike_sharing_molnar_dataset.csv``, the
processed form of the UCI *Bike Sharing* dataset used in C. Molnar's
*Interpretable Machine Learning*. This script applies the same changes to the
UCI original (CC BY 4.0,
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), so the file can
be regenerated from ``day.csv`` alone:

- ``temp``, ``hum`` and ``windspeed`` de-normalized (``47 t - 8`` degrees C,
  ``100 h`` percent, ``67 w``), and ``atemp`` rescaled as ``34 a + 16``
  (not degrees C: the UCI scale would be ``66 a - 16``);
- text labels for ``season``, ``yr`` (2011, 2012), ``mnth``, ``holiday``,
  ``weekday``, ``workingday`` and ``weathersit``; the last two renamed to
  ``workday`` and ``weather`` and moved after ``cnt``;
- ``days_since_2011`` and ``cnt_2d_bfr`` (the count two days earlier) added;
- no rows for 2011-01-01 and 2011-01-02 (no count two days earlier) and for
  2011-03-10;
- written like R's ``write.csv``: text quoted, numbers with up to 15
  significant digits.

Run from the repository root, then compare the two files::

    python resources/rebuild_bike_sharing.py day.csv --output bike_sharing.csv
    cmp bike_sharing.csv src/fgx/datasetting/data/bike_sharing_molnar_dataset.csv
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

_DIGITS = 15
"""Significant digits of the floats R writes in a CSV file."""

FIRST_DAY = pd.Timestamp("2011-01-01")
"""Origin of ``days_since_2011``."""

DROPPED_DAYS = ("2011-03-10",)
"""Days absent from the processed file besides the first two."""

UCI_COLUMNS = (
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
)
"""Columns of the UCI ``day.csv`` file."""

OUTPUT_COLUMNS = (
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
    "workday",
    "weather",
    "days_since_2011",
    "cnt_2d_bfr",
)
"""Columns of the processed file, in order."""

# Scale and offset that turn each normalized UCI value v into scale * v + offset.
SCALES: Mapping[str, tuple[float, float]] = {
    "temp": (47.0, -8.0),
    "atemp": (34.0, 16.0),
    "hum": (100.0, 0.0),
    "windspeed": (67.0, 0.0),
}

_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_WEEKDAYS = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")
_NO_YES = {0: "N", 1: "Y"}

# Text label of each UCI code, by output column: (UCI column, code -> label).
LABELS: Mapping[str, tuple[str, Mapping[int, str]]] = {
    "season": ("season", {1: "WINTER", 2: "SPRING", 3: "SUMMER", 4: "FALL"}),
    "yr": ("yr", {0: "2011", 1: "2012"}),
    "mnth": ("mnth", dict(enumerate(_MONTHS, start=1))),
    "holiday": ("holiday", _NO_YES),
    "weekday": ("weekday", dict(enumerate(_WEEKDAYS))),
    "workday": ("workingday", _NO_YES),
    "weather": ("weathersit", {1: "GOOD", 2: "MISTY", 3: "BAD"}),
}


def read_uci_day(path: Path) -> pd.DataFrame:
    """Read the UCI ``day.csv`` file.

    The normalized measures are parsed with Python's ``float`` so every value
    is the correctly rounded double of its text, whatever the pandas version.

    Args:
        path: The ``day.csv`` file.

    Returns:
        The UCI table.

    Raises:
        ValueError: If a column of :data:`UCI_COLUMNS` is missing.
    """
    day = pd.read_csv(path, converters={column: float for column in SCALES})
    missing = [column for column in UCI_COLUMNS if column not in day.columns]
    if missing:
        raise ValueError(f"{path} is not the UCI day.csv file: missing columns {missing}")
    return day


def rebuild(day: pd.DataFrame) -> pd.DataFrame:
    """Apply the processing of the bundled file to the UCI table.

    Args:
        day: The UCI ``day.csv`` table (see :func:`read_uci_day`).

    Returns:
        The processed table, with the columns of :data:`OUTPUT_COLUMNS`.

    Raises:
        ValueError: If a category column holds a code without a label.
    """
    dates = pd.to_datetime(day["dteday"])
    count_by_date = pd.Series(day["cnt"].to_numpy(), index=dates)
    two_days_before = count_by_date.reindex(dates - pd.Timedelta(days=2)).to_numpy()

    processed = pd.DataFrame(
        {
            "instant": day["instant"],
            "dteday": day["dteday"],
            "casual": day["casual"],
            "registered": day["registered"],
            "cnt": day["cnt"],
            "days_since_2011": (dates - FIRST_DAY).dt.days,
            "cnt_2d_bfr": two_days_before,
        }
    )
    for column, (scale, offset) in SCALES.items():
        processed[column] = day[column] * scale + offset
    for column, (source, labels) in LABELS.items():
        processed[column] = _label(day[source], labels)

    kept = processed["cnt_2d_bfr"].notna() & ~dates.isin(pd.to_datetime(DROPPED_DAYS))
    processed = processed.loc[kept, list(OUTPUT_COLUMNS)].reset_index(drop=True)
    processed["cnt_2d_bfr"] = processed["cnt_2d_bfr"].astype("int64")
    return processed


def _label(codes: pd.Series, labels: Mapping[int, str]) -> pd.Series:
    """Map integer codes to text labels.

    Args:
        codes: Column of UCI codes.
        labels: Label of each code.

    Returns:
        The labels, as text.

    Raises:
        ValueError: If a code has no label.
    """
    unknown = sorted(set(codes) - set(labels))
    if unknown:
        raise ValueError(f"column '{codes.name}' holds codes without a label: {unknown}")
    return codes.map(labels).astype(str)


def to_r_csv(table: pd.DataFrame) -> str:
    """Write a table as R's ``write.csv(table, row.names = FALSE)`` does.

    Text is quoted, integers are written as they are, and floats as
    :func:`r_number` writes them.

    Args:
        table: The table to write.

    Returns:
        The CSV text, one newline-terminated line per row after the header.
    """
    columns = [_format_column(table[column]) for column in table.columns]
    header = ",".join(_quote(str(column)) for column in table.columns)
    rows = pd.concat(columns, axis=1).agg(",".join, axis=1)
    return "\n".join([header, *rows]) + "\n"


def r_number(value: float) -> str:
    """Write a float as R's ``write.csv`` does, with up to 15 significant digits.

    R scales the value to a 15-digit integer in double precision, rounds it
    half to even, drops the trailing zeros and prints the digits left in fixed
    notation. This differs from Python's ``f"{value:.15g}"`` in rare ties:
    ``0.186957 * 47 - 8`` (``temp`` of 2011-02-03) is ``0.786979`` here and
    ``0.786979000000001`` with ``.15g``. Scientific notation, which R uses for
    very small or large values, is not needed for this file.

    Args:
        value: A finite float.

    Returns:
        The text of the value.
    """
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    power = math.floor(math.log10(magnitude)) - _DIGITS + 1
    if -10 < power < 0:
        scaled = magnitude * 10.0**-power
    else:
        scaled = magnitude / 10.0**power
    if scaled < 10.0 ** (_DIGITS - 1):
        scaled *= 10.0
        power -= 1
    digits = str(round(scaled))
    exponent = power + len(digits) - 1
    decimals = max(0, len(digits.rstrip("0")) - exponent - 1)
    return f"{value:.{decimals}f}"


def _format_column(column: pd.Series) -> pd.Series:
    """Format one column as R writes it."""
    if pd.api.types.is_float_dtype(column):
        return column.map(r_number)
    if pd.api.types.is_integer_dtype(column):
        return column.astype(str)
    return column.astype(str).map(_quote)


def _quote(text: str) -> str:
    """Quote a text field, doubling inner quotes."""
    return '"' + text.replace('"', '""') + '"'


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser.

    Returns:
        The parser of the ``day.csv`` path and ``--output``.
    """
    parser = argparse.ArgumentParser(
        prog="python resources/rebuild_bike_sharing.py",
        description="Rebuild fgx's bike-sharing CSV file from the UCI day.csv file.",
    )
    parser.add_argument("day_csv", type=Path, help="the UCI day.csv file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bike_sharing_molnar_dataset.csv"),
        help="file to write (default: bike_sharing_molnar_dataset.csv)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Rebuild the file and report the number of rows written.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Returns:
        The exit code, ``0``.
    """
    args = build_parser().parse_args(argv)
    table = rebuild(read_uci_day(args.day_csv))
    args.output.write_text(to_r_csv(table), encoding="utf-8", newline="\n")
    print(f"Wrote {len(table)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
