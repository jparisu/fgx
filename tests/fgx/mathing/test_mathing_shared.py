from __future__ import annotations

import numpy as np
import pytest

from fgx.mathing._shared import coerce_point, coerce_reference_matrix, coerce_sample_matrix


def test_coerce_reference_matrix_keeps_two_dimensional_input() -> None:
    references = np.arange(6.0).reshape(3, 2)

    assert np.array_equal(coerce_reference_matrix(references, 2), references)


def test_coerce_reference_matrix_reads_scalars_as_rows_for_dimension_one() -> None:
    result = coerce_reference_matrix(np.array([1.0, 2.0, 3.0]), 1)

    assert result.shape == (3, 1)


def test_coerce_reference_matrix_reads_flat_vector_as_consecutive_rows() -> None:
    result = coerce_reference_matrix([1.0, 2.0, 3.0, 4.0], 2)

    assert np.array_equal(result, [[1.0, 2.0], [3.0, 4.0]])


def test_coerce_reference_matrix_keeps_non_finite_values() -> None:
    result = coerce_reference_matrix(np.array([[np.nan, 1.0]]), 2)

    assert np.isnan(result[0, 0])


def test_coerce_reference_matrix_empty_rows() -> None:
    assert coerce_reference_matrix(np.empty((0, 3)), 3).shape == (0, 3)


@pytest.mark.parametrize(
    ("references", "dimension"),
    [(np.ones((2, 3)), 2), (np.ones(5), 2), (np.ones((2, 2, 2)), 2)],
)
def test_coerce_reference_matrix_rejects_mismatched_shapes(
    references: np.ndarray, dimension: int
) -> None:
    with pytest.raises(ValueError):
        coerce_reference_matrix(references, dimension)


def test_coerce_point_flattens_inputs() -> None:
    assert coerce_point(np.array([[1.0, 2.0]])).shape == (2,)
    assert coerce_point(3.0).shape == (1,)  # type: ignore[arg-type]


def test_coerce_sample_matrix_rejects_too_few_rows() -> None:
    with pytest.raises(ValueError):
        coerce_sample_matrix(np.array([1.0]), min_samples=2)
