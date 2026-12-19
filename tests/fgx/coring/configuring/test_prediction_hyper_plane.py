from __future__ import annotations

import numpy as np
import pytest

from fgx.coring.configuring.PredictionHyperPlane import PredictionHyperPlane
from fgx.mathing.dataholding import Grid, HyperPlane


def _grid() -> Grid:
    return Grid({"x": np.array([0.0, 1.0]), "dataset_index": np.arange(3)})


def _plane() -> PredictionHyperPlane:
    probabilities = np.arange(6, dtype=float) / 10.0
    return PredictionHyperPlane(_grid(), {"no": 1.0 - probabilities, "yes": probabilities})


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def test_prediction_hyper_plane_is_a_hyperplane_over_the_grid() -> None:
    grid = _grid()
    plane = PredictionHyperPlane(grid, {"target": np.arange(6.0)})

    assert isinstance(plane, HyperPlane)
    assert plane.grid() is grid
    assert plane.shape() == (2, 3)


def test_prediction_hyper_plane_accepts_columns_of_a_model_output() -> None:
    output = np.arange(12.0).reshape(6, 2)

    plane = PredictionHyperPlane(_grid(), {"a": output[:, 0], "b": output[:, 1]})

    np.testing.assert_array_equal(plane.class_values("b"), [[1.0, 3.0, 5.0], [7.0, 9.0, 11.0]])


def test_prediction_hyper_plane_with_an_empty_dataset_axis_edge_case() -> None:
    grid = Grid({"x": np.array([0.0, 1.0]), "dataset_index": np.arange(0)})

    plane = PredictionHyperPlane(grid, {"target": np.array([])})

    assert plane.shape() == (2, 0)
    assert plane._values.shape == (2, 0)


def test_prediction_hyper_plane_rejects_a_wrong_number_of_predictions() -> None:
    with pytest.raises(ValueError, match="have size 5, expected 6"):
        PredictionHyperPlane(_grid(), {"target": np.arange(5.0)})


# ---------------------------------------------------------------------------
# cells
# ---------------------------------------------------------------------------


def test_cells_are_class_dictionaries_of_python_scalars() -> None:
    plane = _plane()

    assert plane[1, 2] == {"no": 0.5, "yes": 0.5}
    assert type(plane.get(0, 1)["yes"]) is float


def test_cells_are_built_once_on_first_read() -> None:
    plane = _plane()

    assert plane._cells is None
    first = plane._values
    assert plane._values is first


def test_cells_of_object_predictions_use_item_edge_case() -> None:
    values = np.array([np.float32(0.5), "a", None, 1, 2, 3], dtype=object)

    plane = PredictionHyperPlane(_grid(), {"target": values})

    assert [type(cell["target"]) for cell in plane._values[0]] == [float, str, type(None)]


def test_cells_cannot_be_replaced() -> None:
    with pytest.raises(AttributeError, match="cannot be replaced"):
        _plane()._values = np.empty((2, 3), dtype=object)


# ---------------------------------------------------------------------------
# class_names
# ---------------------------------------------------------------------------


def test_class_names_follow_the_model_output_order() -> None:
    assert _plane().class_names() == ["no", "yes"]


def test_class_names_match_the_cell_keys() -> None:
    plane = _plane()

    assert list(plane[0, 0]) == plane.class_names()


def test_class_names_of_a_regression_edge_case() -> None:
    assert PredictionHyperPlane(_grid(), {"target": np.zeros(6)}).class_names() == ["target"]


def test_class_names_are_a_copy() -> None:
    plane = _plane()

    plane.class_names().append("extra")

    assert plane.class_names() == ["no", "yes"]


# ---------------------------------------------------------------------------
# class_values
# ---------------------------------------------------------------------------


def test_class_values_are_shaped_like_the_grid() -> None:
    values = _plane().class_values("yes")

    np.testing.assert_allclose(values, [[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]])


def test_class_values_keep_the_model_dtype() -> None:
    plane = PredictionHyperPlane(_grid(), {"target": np.arange(6, dtype=np.int32)})

    assert plane.class_values("target").dtype == np.int32


def test_class_values_are_read_only_edge_case() -> None:
    values = _plane().class_values("no")

    with pytest.raises(ValueError):
        values[0, 0] = 5.0


def test_class_values_reject_unknown_classes() -> None:
    with pytest.raises(KeyError):
        _plane().class_values("maybe")
