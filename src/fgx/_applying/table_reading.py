"""Read an uploaded CSV or TSV table into a DataFrame."""

from __future__ import annotations

import csv
import io
import re

from pandas import DataFrame, read_csv
from pandas.errors import EmptyDataError, ParserError

from fgx._applying._shared import DEFAULT_TABLE_NAME, is_text_column

MAX_TABLE_BYTES = 50 * 1024 * 1024
"""Largest table accepted, in bytes (the web app accepts the same)."""

_DELIMITERS = (",", ";", "\t", "|")
_SNIFFED_LINES = 50
_COMMA_DECIMAL = re.compile(r"^[+-]?\d+(,\d+)?$")


def read_table(content: str | bytes, filename: str = DEFAULT_TABLE_NAME) -> DataFrame:
    """Read a delimited text table with a header row.

    The delimiter (comma, semicolon, tab or ``|``) is the one that splits the
    first lines into the same number of fields. Bytes are decoded as UTF-8,
    with or without a byte order mark. With semicolons, numbers written with a
    decimal comma (``1,5``) are read as numbers. Spaces after a delimiter and
    around the column names are ignored.

    Args:
        content: The file content, as text or bytes.
        filename: Name of the file, used in error messages and to recognize a
            ``.tsv`` file.

    Returns:
        The table, one column per field of the header row.

    Raises:
        TypeError: If ``content`` is neither text nor bytes.
        ValueError: If the content is empty, larger than
            :data:`MAX_TABLE_BYTES`, not UTF-8, cannot be parsed, has fewer
            than two columns, or has no data row.
    """
    text = _decode(content, filename)
    if text.strip() == "":
        raise ValueError(f"{filename} is empty")
    delimiter = _delimiter(text, filename)
    if delimiter is None:
        raise ValueError(
            f"{filename} has a single column: a table needs a header row and at least two "
            "columns separated by commas, semicolons, tabs or |"
        )
    frame = _parse(text, delimiter, filename)
    if delimiter == ";":
        frame = _with_decimal_commas(text, frame, filename)
    if frame.shape[1] < 2:
        raise ValueError(f"{filename} needs at least two columns: the features and the target")
    if len(frame) == 0:
        raise ValueError(f"{filename} has a header row but no data rows")
    return frame


def _decode(content: str | bytes, filename: str) -> str:
    """Return the content as text without a byte order mark.

    Raises:
        TypeError: If ``content`` is neither text nor bytes.
        ValueError: If the content is too large or not UTF-8.
    """
    if isinstance(content, (bytes, bytearray)):
        size = len(content)
    elif isinstance(content, str):
        size = len(content)
    else:
        raise TypeError(f"the table content must be text or bytes, got {type(content).__name__}")
    if size > MAX_TABLE_BYTES:
        limit = MAX_TABLE_BYTES // (1024 * 1024)
        raise ValueError(f"{filename} is larger than {limit} MB; use a smaller sample")
    if isinstance(content, str):
        return content.removeprefix("﻿")
    try:
        return bytes(content).decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{filename} is not UTF-8 text; save it as CSV with UTF-8") from error


def _delimiter(text: str, filename: str) -> str | None:
    """Return the delimiter of the table, or ``None`` when every line is one field."""
    lines = [line for line in text.splitlines()[: _SNIFFED_LINES + 1] if line.strip() != ""]
    if filename.lower().endswith((".tsv", ".tab")) and "\t" in lines[0]:
        return "\t"
    best: tuple[bool, int] | None = None
    chosen: str | None = None
    for delimiter in _DELIMITERS:
        counts = [len(row) for row in csv.reader(lines, delimiter=delimiter)]
        if counts[0] < 2:
            continue
        score = (len(set(counts)) == 1, counts[0])
        if best is None or score > best:
            best, chosen = score, delimiter
    return chosen


def _parse(text: str, delimiter: str, filename: str, decimal: str = ".") -> DataFrame:
    """Parse the table with pandas and strip the column names.

    Raises:
        ValueError: If pandas cannot parse the text.
    """
    try:
        frame = read_csv(io.StringIO(text), sep=delimiter, decimal=decimal, skipinitialspace=True)
    except (ParserError, EmptyDataError, UnicodeError) as error:
        raise ValueError(f"Could not read {filename} as a table: {error}") from error
    names = [str(column).strip() for column in frame.columns]
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise ValueError(f"{filename} has duplicated column names: {duplicated}")
    frame.columns = names
    return frame


def _with_decimal_commas(text: str, frame: DataFrame, filename: str) -> DataFrame:
    """Return the table re-read with decimal commas when some text columns are such numbers."""
    for column in frame.columns:
        values = frame[column].dropna()
        if is_text_column(frame[column]) and len(values) > 0:
            if all(_COMMA_DECIMAL.match(str(value).strip()) for value in values):
                return _parse(text, ";", filename, decimal=",")
    return frame
