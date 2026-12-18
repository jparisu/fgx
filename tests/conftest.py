"""
Pytest configuration for generated-project tests.
"""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

# Add src directory to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from fgx.mathing.randoming import set_seed  # noqa: E402


@pytest.fixture(autouse=True)
def _seed_default_rng() -> Iterator[None]:
    """Re-seed fgx's default random generator with 42 before every test.

    Every stochastic path in fgx goes through the library default generator
    when no ``rng`` is given, so each test starts from the same state no matter
    which tests ran before it.
    """
    set_seed(42)
    yield


@pytest.fixture
def sample_data():
    """Provide sample data for tests."""
    return {"value": 42, "data": [1, 2, 3, 4, 5]}


@pytest.fixture
def sample_value():
    """Provide a sample value for tests."""
    return 10
