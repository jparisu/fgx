from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing.localiting.marginalizing._shared import (
    Limits,
    assign_bin,
    assign_bins,
    assign_in_range,
)

_LIMITS = np.linspace(0.0, 1.0, 5)
_VALUES = np.array(
    [-1.3, -0.25, 0.0, 0.1, 0.25, 0.5, 0.99, 1.0, 1.01, 2.6, np.nan, np.inf, -np.inf]
)


def _scalar_bins(values: np.ndarray, limits: np.ndarray, mode: Limits) -> list[int | None]:
    return [assign_bin(float(value), limits, mode) for value in values]


def _vector_bins(values: np.ndarray, limits: np.ndarray, mode: Limits) -> list[int | None]:
    indices, valid = assign_bins(values, limits, mode)
    return [int(index) if ok else None for index, ok in zip(indices, valid, strict=True)]


# ---------------------------------------------------------------------------
# assign_bin
# ---------------------------------------------------------------------------


def test_assign_bin_zero_mode_inside_and_outside() -> None:
    assert assign_bin(0.3, _LIMITS, Limits.ZERO) == 1
    assert assign_bin(1.5, _LIMITS, Limits.ZERO) is None


def test_assign_bin_extended_mode_continues_edge_widths() -> None:
    assert assign_bin(-0.3, _LIMITS, Limits.EXTENDED) == -2
    assert assign_bin(1.3, _LIMITS, Limits.EXTENDED) == 5


def test_assign_bin_upper_limit_belongs_to_last_bin() -> None:
    assert assign_bin(1.0, _LIMITS, Limits.ZERO) == 3
    assert assign_bin(5.0, _LIMITS, Limits.LAST) == 3


@pytest.mark.parametrize("mode", list(Limits))
def test_assign_bin_nan_has_no_bin(mode: Limits) -> None:
    assert assign_bin(float("nan"), _LIMITS, mode) is None


def test_assign_bin_extended_infinite_value_has_no_bin() -> None:
    assert assign_bin(float("inf"), _LIMITS, Limits.EXTENDED) is None


def test_assign_in_range_clamps_to_valid_indices() -> None:
    assert assign_in_range(0.0, _LIMITS) == 0
    assert assign_in_range(1.0, _LIMITS) == 3


# ---------------------------------------------------------------------------
# assign_bins (vectorized)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", list(Limits))
def test_assign_bins_matches_assign_bin_for_every_mode(mode: Limits) -> None:
    assert _vector_bins(_VALUES, _LIMITS, mode) == _scalar_bins(_VALUES, _LIMITS, mode)


@pytest.mark.parametrize("mode", list(Limits))
def test_assign_bins_matches_assign_bin_on_random_values(mode: Limits) -> None:
    values = np.random.Generator(np.random.PCG64(0)).uniform(-3.0, 4.0, 500)
    limits = np.array([-1.0, 0.5, 2.0, 3.5])

    assert _vector_bins(values, limits, mode) == _scalar_bins(values, limits, mode)


def test_assign_bins_empty_input_returns_empty_arrays() -> None:
    indices, valid = assign_bins(np.array([]), _LIMITS, Limits.ZERO)

    assert indices.shape == (0,)
    assert valid.shape == (0,)


def test_assign_bins_single_bin_limits() -> None:
    limits = np.array([2.0, 3.0])

    assert _vector_bins(np.array([1.0, 2.5, 4.5]), limits, Limits.EXTENDED) == [-1, 0, 2]


def test_assign_bins_rejects_non_numeric_values() -> None:
    with pytest.raises(ValueError):
        assign_bins(np.array(["a"]), _LIMITS, Limits.ZERO)
