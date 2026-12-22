"""Pytest configuration shared by every fgx test.

- Puts ``src`` first on the import path, so the tests use the checkout.
- Re-seeds the fgx default random generator before each test.
- Adds the ``plotly`` marker to every test that uses a plotly fixture, so
  ``pytest -m "not plotly"`` deselects them on a core install (without the
  ``plotly`` extra) instead of reporting them as skipped.
"""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

# Add src directory to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from fgx.mathing.randoming import set_seed  # noqa: E402

PLOTLY_FIXTURES = frozenset({"go", "plotly_canvas", "static_export"})
"""Fixtures that need plotly (defined in ``tests/fgx/visualizing``); see the hook below."""


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Add the ``plotly`` marker to every test that requests a plotly fixture.

    The fixtures skip the test when plotly is missing; the marker also lets
    ``-m "not plotly"`` deselect it. The hook runs first, before pytest filters
    the items by marker.

    Args:
        items: The collected tests, marked in place.
    """
    for item in items:
        if PLOTLY_FIXTURES.intersection(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.plotly)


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
