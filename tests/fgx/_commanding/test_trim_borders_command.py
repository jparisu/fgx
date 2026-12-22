"""Unit tests for the fgx trim-borders command."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from fgx._commanding import main
from fgx._commanding.trim_borders_command import add_trim_borders_arguments, run_trim_borders

pytestmark = pytest.mark.image
Image = pytest.importorskip("PIL.Image")


def _image(path: Path, size: tuple[int, int] = (40, 30)) -> Path:
    image = Image.new("RGB", size, "white")
    image.paste((200, 0, 0), (10, 5, 20, 15))
    image.save(path)
    return path


def _args(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_trim_borders_arguments(parser)
    return parser.parse_args(list(argv))


def test_trim_borders_writes_the_trimmed_image_beside_the_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _image(tmp_path / "figure.png")

    assert main(["trim-borders", str(source)]) == 0

    with Image.open(tmp_path / "figure_trimmed.png") as trimmed:
        assert trimmed.size == (10, 10)
    assert "removed 30 px horizontally, 20 px vertically" in capsys.readouterr().out


def test_trim_borders_in_place_and_to_an_output(tmp_path: Path) -> None:
    source = _image(tmp_path / "figure.png")
    output = tmp_path / "out" / "small.png"

    assert run_trim_borders(_args(str(source), "-o", str(output), "-q")) == 0
    assert run_trim_borders(_args(str(source), "--in-place", "-q")) == 0

    with Image.open(output) as first, Image.open(source) as second:
        assert first.size == second.size == (10, 10)


def test_trim_borders_without_a_border_copies_the_image_edge_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "full.png"
    Image.new("RGB", (5, 5), (0, 0, 0)).save(source)

    assert run_trim_borders(_args(str(source))) == 0
    assert "No white border found" in capsys.readouterr().out


def test_trim_borders_reports_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_trim_borders(_args(str(tmp_path / "missing.png"))) == 1
    assert "input file not found" in capsys.readouterr().err
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    assert run_trim_borders(_args(str(broken)), prog="fgx-trim-borders") == 1
    assert capsys.readouterr().err.startswith("fgx-trim-borders: error: ")


def test_trim_borders_without_pillow_explains_the_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _image(tmp_path / "figure.png")

    def missing(*args: object, **kwargs: object) -> None:
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr("fgx._commanding.trim_borders_command.trim_white_borders", missing)

    assert run_trim_borders(_args(str(source))) == 1
    assert '"fgx[image] @ git+https://github.com/jparisu/fgx.git"' in capsys.readouterr().err
