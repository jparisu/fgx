from __future__ import annotations

import numpy as np
import pytest

from fgx.coring.configuring.basing import RegressionBaseConfiguration


def test_regression_classes_returns_target() -> None:
    dataset = np.array([[1.0], [2.0]])
    configuration = RegressionBaseConfiguration(
        model=lambda X: X[:, 0] * 2.0,
        dataset=dataset,
    )

    assert configuration.classes() == ["target"]


def test_regression_predict_returns_the_numeric_output() -> None:
    configuration = RegressionBaseConfiguration(
        model=lambda X: X[:, 0] + 1.0, dataset=np.zeros((2, 1))
    )

    np.testing.assert_array_equal(
        configuration.predict(np.array([[1.0], [2.0]]))["target"], [2.0, 3.0]
    )


def test_regression_predict_accepts_integer_output() -> None:
    configuration = RegressionBaseConfiguration(
        model=lambda X: np.arange(len(X)), dataset=np.zeros((2, 1))
    )

    assert configuration.predict(np.zeros((3, 1)))["target"].tolist() == [0, 1, 2]


def test_regression_predict_rejects_labels_and_points_to_classification() -> None:
    configuration = RegressionBaseConfiguration(
        model=lambda X: np.array(["neg"] * len(X)), dataset=np.zeros((2, 1))
    )

    with pytest.raises(TypeError, match="ClassificationBaseConfiguration"):
        configuration.predict(np.zeros((2, 1)))


def test_regression_predict_rejects_mixed_labels_edge_case() -> None:
    configuration = RegressionBaseConfiguration(
        model=lambda X: np.array([1.0, "neg"], dtype=object), dataset=np.zeros((2, 1))
    )

    with pytest.raises(TypeError, match="such as '1.0'"):
        configuration.predict(np.zeros((2, 1)))
