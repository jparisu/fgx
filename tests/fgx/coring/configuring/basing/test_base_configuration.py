from __future__ import annotations

from abc import ABC

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.basing import BaseConfiguration


class ConcreteBaseConfiguration(BaseConfiguration):
    def __init__(self, model, dataset, class_names: list[str] | None = None) -> None:
        super().__init__(model=model, dataset=dataset)
        self._class_names = ["target"] if class_names is None else class_names

    def classes(self) -> list[str]:
        return self._class_names


def test_base_configuration_is_abstract_base_class() -> None:
    assert issubclass(BaseConfiguration, ABC)


def test_features_returns_dataframe_column_names() -> None:
    dataset = pd.DataFrame({"age": [20, 30], "income": [1000, 2000]})
    configuration = ConcreteBaseConfiguration(
        model=lambda X: np.asarray(X["age"].to_numpy(), dtype=float),
        dataset=dataset,
    )

    assert configuration.features() == ["age", "income"]


def test_features_returns_array_feature_labels() -> None:
    dataset = np.array([[1.0, 2.0], [3.0, 4.0]])
    configuration = ConcreteBaseConfiguration(
        model=lambda X: np.asarray(X[:, 0], dtype=float),
        dataset=dataset,
    )

    assert configuration.features() == ["feature_0", "feature_1"]


def test_predict_returns_class_keyed_arrays_for_single_output() -> None:
    dataset = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})
    configuration = ConcreteBaseConfiguration(
        model=lambda X: np.asarray(X["feature"].to_numpy(), dtype=float),
        dataset=dataset,
    )

    predictions = configuration.predict(dataset)

    assert list(predictions.keys()) == ["target"]
    np.testing.assert_array_equal(predictions["target"], np.array([1.0, 2.0, 3.0]))


def test_predict_returns_class_keyed_arrays_for_multi_output() -> None:
    dataset = np.array([[1.0, 10.0], [2.0, 20.0]])
    configuration = ConcreteBaseConfiguration(
        model=lambda X: np.column_stack((X[:, 0], X[:, 1])),
        dataset=dataset,
        class_names=["first", "second"],
    )

    predictions = configuration.predict(dataset)

    assert list(predictions.keys()) == ["first", "second"]
    np.testing.assert_array_equal(predictions["first"], np.array([1.0, 2.0]))
    np.testing.assert_array_equal(predictions["second"], np.array([10.0, 20.0]))


def test_get_real_predictions_uses_cached_values() -> None:
    dataset = np.array([[1.0], [2.0], [3.0]])
    call_count = 0

    def model(X: np.ndarray) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return X[:, 0]

    configuration = ConcreteBaseConfiguration(model=model, dataset=dataset)

    first = configuration.get_real_predictions()
    second = configuration.get_real_predictions()

    assert first is second
    assert call_count == 1


def test_get_real_predictions_supports_single_row_dataset() -> None:
    dataset = pd.DataFrame({"feature": [42.0]})
    configuration = ConcreteBaseConfiguration(
        model=lambda X: np.asarray(X["feature"].to_numpy(), dtype=float),
        dataset=dataset,
    )

    predictions = configuration.get_real_predictions()

    np.testing.assert_array_equal(predictions["target"], np.array([42.0]))


def test_predict_propagates_model_errors_for_incompatible_input() -> None:
    dataset = np.array([[1.0, 2.0]])
    configuration = ConcreteBaseConfiguration(
        model=lambda X: (_ for _ in ()).throw(ValueError("bad shape")),
        dataset=dataset,
    )

    with pytest.raises(ValueError, match="bad shape"):
        configuration.predict(np.array([[1.0]]))
