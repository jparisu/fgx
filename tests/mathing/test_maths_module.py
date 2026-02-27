import pytest

from fgx.mathing.maths import reckon_silverman_bandwidth


def test_reckon_silverman_bandwidth_value() -> None:
    value = reckon_silverman_bandwidth(samples=100, sigma=2.0)
    assert value == pytest.approx(1.06 * 2.0 * (100 ** (-1 / 5)))
