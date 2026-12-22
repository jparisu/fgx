"""Unit tests for the fgx and fgx-trim-borders entry points."""

from __future__ import annotations

import argparse
import subprocess
import sys

import pytest

from fgx import __version__
from fgx._commanding import build_parser, main, trim_borders_main


def test_build_parser_has_the_subcommands() -> None:
    parser = build_parser()

    plot = parser.parse_args(["plot", "--dataset", "penguins"])
    datasets = parser.parse_args(["datasets"])
    trim = parser.parse_args(["trim-borders", "image.png"])

    assert (plot.command, plot.dataset) == ("plot", "penguins")
    assert datasets.command == "datasets"
    assert (trim.command, str(trim.input)) == ("trim-borders", "image.png")
    assert all(callable(args.handler) for args in (plot, datasets, trim))


def test_main_prints_the_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"fgx {__version__}"


def test_main_prints_the_help_of_a_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plot", "--help"]) == 0
    help_text = capsys.readouterr().out
    assert "--bandwidth-factor" in help_text
    assert "examples:" in help_text


def test_main_without_a_command_is_a_usage_error_edge_case(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([]) == 2
    assert "required: COMMAND" in capsys.readouterr().err


def test_main_rejects_unknown_commands_and_options(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate"]) == 2
    assert main(["plot", "--grid-size", "many"]) == 2
    assert "invalid int value" in capsys.readouterr().err


def test_build_parser_rejects_unknown_datasets() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["plot", "--dataset", "nope"])
    assert isinstance(build_parser(), argparse.ArgumentParser)


def test_trim_borders_main_uses_the_legacy_program_name(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert trim_borders_main(["--help"]) == 0
    assert "usage: fgx-trim-borders" in capsys.readouterr().out
    assert trim_borders_main(["missing.png"]) == 1
    assert "fgx-trim-borders: error: input file not found" in capsys.readouterr().err


def test_trim_borders_main_rejects_out_of_range_values_edge_case(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert trim_borders_main(["image.png", "--tolerance", "256"]) == 2
    assert "must be in [0, 255]" in capsys.readouterr().err


def test_python_m_fgx_prints_the_version() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "fgx", "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    assert completed.returncode == 0
    assert completed.stdout.strip() == f"fgx {__version__}"
