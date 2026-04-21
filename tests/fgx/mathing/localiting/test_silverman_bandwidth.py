from __future__ import annotations

from math import isclose

import numpy as np
import pytest

from fgx.mathing.localiting import silverman_bandwidth


def test_silverman_bandwidth_returns_positive_values_per_dimension() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [1.0, 3.0],
            [2.0, 5.0],
            [3.0, 7.0],
        ]
    )

    bandwidth = silverman_bandwidth(data)

    assert bandwidth.shape == (2,)
    assert np.all(bandwidth > 0.0)


def test_silverman_bandwidth_matches_per_dimension_formula() -> None:
    data = np.array(
        [
            [0.0, 1.0],
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
        ]
    )

    bandwidth = silverman_bandwidth(data)
    sample_count = data.shape[0]
    expected = 1.06 * np.std(data, axis=0, ddof=1) * sample_count ** (-1.0 / 5.0)

    assert np.allclose(bandwidth, expected)


def test_silverman_bandwidth_supports_one_dimensional_input() -> None:
    data = np.array([1.0, 2.0, 4.0, 8.0])

    bandwidth = silverman_bandwidth(data)

    assert bandwidth.shape == (1,)
    assert isclose(
        bandwidth[0],
        1.06 * np.std(data, ddof=1) * data.shape[0] ** (-1.0 / 5.0),
    )


def test_silverman_bandwidth_rejects_single_sample_data() -> None:
    with pytest.raises(ValueError):
        silverman_bandwidth(np.array([[1.0, 2.0]]))
