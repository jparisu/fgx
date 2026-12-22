"""Unit tests for the package-private helpers of fgx._commanding."""

from __future__ import annotations

import argparse

import pytest

from fgx._commanding import _shared


def test_report_error_prints_on_standard_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert _shared.report_error("fgx plot", ValueError("bad value")) == 1
    captured = capsys.readouterr()
    assert captured.err == "fgx plot: error: bad value\n"
    assert captured.out == ""


@pytest.mark.parametrize(
    ("text", "expected"), [("300", 300), ("all", None), ("None", None), (" null ", None)]
)
def test_optional_count(text: str, expected: int | None) -> None:
    assert _shared.optional_count(text) == expected


def test_optional_count_keeps_zero_for_the_configuration_to_check_edge_case() -> None:
    assert _shared.optional_count("0") == 0


def test_optional_count_rejects_other_text() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="whole number or 'all'"):
        _shared.optional_count("many")


@pytest.mark.parametrize(
    ("text", "expected"), [("mnth=12", ("mnth", 12.0)), ("a=b=7.5", ("a=b", 7.5))]
)
def test_column_period(text: str, expected: tuple[str, float]) -> None:
    assert _shared.column_period(text) == expected


@pytest.mark.parametrize("text", ["mnth", "=12", "mnth=twelve"])
def test_column_period_rejects_malformed_text(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        _shared.column_period(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("n_estimators=200", ("n_estimators", 200)),
        ("hidden_layer_sizes=[32, 16]", ("hidden_layer_sizes", [32, 16])),
        ("max_depth=null", ("max_depth", None)),
        ("max_features=sqrt", ("max_features", "sqrt")),
        ("bootstrap=false", ("bootstrap", False)),
    ],
)
def test_parameter_reads_json_values(text: str, expected: tuple[str, object]) -> None:
    assert _shared.parameter(text) == expected


def test_parameter_with_an_empty_value_is_text_edge_case() -> None:
    assert _shared.parameter("criterion=") == ("criterion", "")


@pytest.mark.parametrize("text", ["n_estimators", "=3"])
def test_parameter_rejects_text_without_a_name(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="NAME=VALUE"):
        _shared.parameter(text)


@pytest.mark.parametrize(("text", "expected"), [("0", 0), ("255", 255), ("10", 10)])
def test_channel_value(text: str, expected: int) -> None:
    assert _shared.channel_value(text) == expected


@pytest.mark.parametrize("text", ["-1", "256", "white"])
def test_channel_value_rejects_out_of_range_text(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        _shared.channel_value(text)
