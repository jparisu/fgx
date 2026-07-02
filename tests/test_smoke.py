import re

from fgx import __version__


def test_version_exposed() -> None:
    assert isinstance(__version__, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__) is not None


def test_version_matches_installed_metadata() -> None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("fgx")
    except PackageNotFoundError:
        return

    assert __version__ == installed
