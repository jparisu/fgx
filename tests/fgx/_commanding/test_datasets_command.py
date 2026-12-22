"""Unit tests for the fgx datasets command."""

from __future__ import annotations

import argparse

import pytest

from fgx._commanding import main
from fgx._commanding.datasets_command import add_datasets_parser, datasets_table, run_datasets
from fgx.datasetting import dataset_metadata, dataset_names


def test_datasets_prints_the_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["datasets"]) == 0

    printed = capsys.readouterr().out
    assert printed.splitlines()[0].split() == ["name", "task", "target", "license"]
    assert "bike_sharing" in printed and "CC0-1.0" in printed
    assert "fgx datasets --credits NAME" in printed


def test_datasets_credits_prints_the_full_credit(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["datasets", "--credits", "penguins"]) == 0

    printed = capsys.readouterr().out
    assert printed.startswith("penguins: classification, target 'species'")
    assert dataset_metadata("penguins").credit() in printed


def test_datasets_table_has_one_aligned_line_per_dataset_edge_case() -> None:
    lines = datasets_table().splitlines()

    assert len(lines) == len(dataset_names()) + 1
    task_column = lines[0].index("task")
    assert all(line[task_column - 2 : task_column] == "  " for line in lines)


def test_datasets_rejects_unknown_credits(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["datasets", "--credits", "nope"]) == 2
    assert "invalid choice" in capsys.readouterr().err


def test_add_datasets_parser_sets_the_handler() -> None:
    parser = argparse.ArgumentParser()
    add_datasets_parser(parser.add_subparsers(dest="command"))

    args = parser.parse_args(["datasets"])

    assert args.handler is run_datasets
    assert args.credits is None
