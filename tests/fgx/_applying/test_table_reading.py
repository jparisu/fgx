"""Unit tests for read_table."""

from __future__ import annotations

import pytest
from pandas.api.types import is_float_dtype, is_integer_dtype

from fgx._applying import MAX_TABLE_BYTES, read_table


def test_reads_a_comma_separated_table() -> None:
    frame = read_table("size,color,label\n1.5,red,1\n2.0,blue,0\n")

    assert list(frame.columns) == ["size", "color", "label"]
    assert len(frame) == 2
    assert is_float_dtype(frame["size"])
    assert is_integer_dtype(frame["label"])


@pytest.mark.parametrize(
    ("text", "filename"),
    [
        ("a;b;c\n1;x;2\n3;y;4\n", "data.csv"),
        ("a\tb\tc\n1\tx\t2\n3\ty\t4\n", "data.tsv"),
        ("a|b|c\n1|x|2\n3|y|4\n", "data.txt"),
        ('a,b,c\n1,"x, y",2\n3,z,4\n', "data.csv"),
    ],
)
def test_detects_the_delimiter(text: str, filename: str) -> None:
    frame = read_table(text, filename)

    assert list(frame.columns) == ["a", "b", "c"]
    assert frame["a"].tolist() == [1, 3]


def test_decodes_utf8_bytes_with_a_byte_order_mark() -> None:
    frame = read_table("﻿city,temp\nMálaga,20.5\nOslo,3.1\n".encode())

    assert list(frame.columns) == ["city", "temp"]
    assert frame["city"].tolist() == ["Málaga", "Oslo"]


def test_reads_decimal_commas_with_semicolons_edge_case() -> None:
    frame = read_table("x;y;name\n1,5;2;a\n-0,25;3;b\n")

    assert is_float_dtype(frame["x"])
    assert frame["x"].tolist() == [1.5, -0.25]


def test_strips_spaces_around_names_and_values_edge_case() -> None:
    frame = read_table(" a , b\n1, x\n2, y\n")

    assert list(frame.columns) == ["a", "b"]
    assert frame["b"].tolist() == ["x", "y"]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("", "empty"),
        ("   \n\n", "empty"),
        ("a\n1\n2\n", "single column"),
        ("a,b\n", "no data rows"),
        ("a,a ,b\n1,2,3\n", "duplicated column names"),
        (b"a,b\n\xff\xfe,1\n", "not UTF-8"),
    ],
)
def test_rejects_unusable_tables(content: str | bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        read_table(content, "upload.csv")


def test_rejects_oversized_tables_and_other_types() -> None:
    with pytest.raises(ValueError, match="larger than"):
        read_table(b"a,b\n" + b"1" * MAX_TABLE_BYTES)
    with pytest.raises(TypeError, match="text or bytes"):
        read_table(42)  # type: ignore[arg-type]
