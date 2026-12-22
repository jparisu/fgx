from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.distributing.sampling._shared import (
    histogram_bin,
    histogram_bins,
    histogram_pdf,
    resample_rows,
)
from fgx.mathing.localiting.marginalizing import Limits
from fgx.mathing.randoming import RandomGenerator

_LIMITS = [np.array([0.0, 0.5, 1.0]), np.array([0.0, 1.0, 2.0, 3.0])]


def _samples() -> np.ndarray:
    return np.array([[0.1, 0.5], [0.6, 2.5], [0.9, 1.5], [1.4, 0.2], [-0.2, 2.9], [0.4, 0.4]])


# ---------------------------------------------------------------------------
# histogram_bins
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", list(Limits))
def test_histogram_bins_match_histogram_bin_per_row(mode: Limits) -> None:
    samples = _samples()

    indices, covered = histogram_bins(samples, bin_limits=_LIMITS, mode=mode)

    for row, sample in enumerate(samples):
        expected = histogram_bin(sample, bin_limits=_LIMITS, mode=mode)
        assert covered[row] == (expected is not None)
        if expected is not None:
            assert tuple(int(value) for value in indices[row]) == expected


def test_histogram_bins_shapes() -> None:
    indices, covered = histogram_bins(_samples(), bin_limits=_LIMITS, mode=Limits.LAST)

    assert indices.shape == (6, 2)
    assert covered.shape == (6,)
    assert covered.all()


def test_histogram_bins_empty_samples() -> None:
    indices, covered = histogram_bins(np.empty((0, 2)), bin_limits=_LIMITS, mode=Limits.ZERO)

    assert indices.shape == (0, 2)
    assert covered.shape == (0,)


def test_histogram_bins_reject_non_numeric_samples() -> None:
    with pytest.raises(ValueError):
        histogram_bins(np.array([["a", "b"]]), bin_limits=_LIMITS, mode=Limits.ZERO)


def test_histogram_pdf_counts_only_samples_in_the_same_bin() -> None:
    density = histogram_pdf(
        samples=_samples(), point=np.array([0.2, 0.3]), bin_limits=_LIMITS, mode=Limits.ZERO
    )

    # Two of six samples share the [0, 0.5) x [0, 1) bin of area 0.5.
    assert density == pytest.approx((2.0 / 6.0) / 0.5)


# ---------------------------------------------------------------------------
# resample_rows
# ---------------------------------------------------------------------------


def test_resample_rows_draws_stored_rows_reproducibly() -> None:
    samples = _samples()

    first = resample_rows(samples, 10, RandomGenerator(3))
    second = resample_rows(samples, 10, 3)

    assert first.shape == (10, 2)
    assert np.array_equal(first, second)
    assert all(any(np.array_equal(row, source) for source in samples) for row in first)


def test_resample_rows_respects_zero_weights() -> None:
    samples = _samples()
    weights = np.zeros(6)
    weights[2] = 1.0

    drawn = resample_rows(samples, 8, 1, weights=weights)

    assert np.all(drawn == samples[2])


def test_resample_rows_zero_rows_keeps_the_dimension() -> None:
    assert resample_rows(_samples(), 0, 0).shape == (0, 2)


def test_resample_rows_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        resample_rows(_samples(), -1, 0)
    with pytest.raises(TypeError):
        resample_rows(_samples(), 2, 1.5)  # type: ignore[arg-type]
