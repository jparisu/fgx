from __future__ import annotations

import warnings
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

    first = configuration.real_predictions()
    second = configuration.real_predictions()

    assert first is second
    assert call_count == 1


def test_get_real_predictions_supports_single_row_dataset() -> None:
    dataset = pd.DataFrame({"feature": [42.0]})
    with pytest.warns(UserWarning, match="single row"):
        configuration = ConcreteBaseConfiguration(
            model=lambda X: np.asarray(X["feature"].to_numpy(), dtype=float),
            dataset=dataset,
        )

    predictions = configuration.real_predictions()

    np.testing.assert_array_equal(predictions["target"], np.array([42.0]))


def test_predict_propagates_model_errors_for_incompatible_input() -> None:
    dataset = np.array([[1.0, 2.0], [3.0, 4.0]])
    configuration = ConcreteBaseConfiguration(
        model=lambda X: (_ for _ in ()).throw(ValueError("bad shape")),
        dataset=dataset,
    )

    with pytest.raises(ValueError, match="bad shape"):
        configuration.predict(np.array([[1.0]]))


def test_constructor_accepts_unique_integer_column_labels() -> None:
    dataset = pd.DataFrame(np.array([[1.0, 2.0], [3.0, 4.0]]))
    configuration = ConcreteBaseConfiguration(model=lambda X: X[0].to_numpy(), dataset=dataset)

    assert configuration.features() == ["0", "1"]


def test_constructor_accepts_an_array_dataset_without_column_names() -> None:
    configuration = ConcreteBaseConfiguration(model=lambda X: X[:, 0], dataset=np.zeros((2, 2)))

    assert configuration.features() == ["feature_0", "feature_1"]


def test_constructor_rejects_duplicated_column_names() -> None:
    dataset = pd.DataFrame([[1.0, 2.0, 3.0]], columns=["x", "x", "y"])

    with pytest.raises(ValueError, match=r"duplicated column names: \['x'\]"):
        ConcreteBaseConfiguration(model=lambda X: X["y"].to_numpy(), dataset=dataset)


def test_constructor_rejects_labels_that_clash_as_strings_edge_case() -> None:
    dataset = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=[1, "1", "b", "b"])

    with pytest.raises(ValueError, match=r"duplicated column names: \['1', 'b'\]"):
        ConcreteBaseConfiguration(model=lambda X: X["b"].to_numpy(), dataset=dataset)


def test_constructor_rejects_a_model_that_is_not_callable() -> None:
    class Estimator:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.zeros(len(X))

    with pytest.raises(TypeError, match=r"model\.predict"):
        ConcreteBaseConfiguration(model=Estimator(), dataset=np.zeros((3, 1)))  # type: ignore[arg-type]


def test_constructor_accepts_a_bound_method_and_a_plain_function() -> None:
    class Estimator:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.zeros(len(X))

    by_method = ConcreteBaseConfiguration(model=Estimator().predict, dataset=np.zeros((3, 1)))
    by_function = ConcreteBaseConfiguration(
        model=lambda X: np.ones(len(X)), dataset=np.zeros((3, 1))
    )

    assert by_method.predict(np.zeros((2, 1)))["target"].tolist() == [0.0, 0.0]
    assert by_function.predict(np.zeros((2, 1)))["target"].tolist() == [1.0, 1.0]


def test_constructor_rejects_an_empty_dataframe() -> None:
    with pytest.raises(ValueError, match="no rows"):
        ConcreteBaseConfiguration(model=lambda X: np.zeros(len(X)), dataset=pd.DataFrame({"x": []}))


def test_constructor_rejects_an_empty_array_edge_case() -> None:
    with pytest.raises(ValueError, match="no rows"):
        ConcreteBaseConfiguration(model=lambda X: np.zeros(len(X)), dataset=np.zeros((0, 2)))


def test_constructor_does_not_warn_from_two_rows() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ConcreteBaseConfiguration(model=lambda X: np.zeros(len(X)), dataset=np.zeros((2, 1)))


def test_predict_rejects_non_numeric_output() -> None:
    configuration = ConcreteBaseConfiguration(
        model=lambda X: np.array(["a"] * len(X)), dataset=np.zeros((2, 1))
    )

    with pytest.raises(TypeError, match="non-numeric values such as 'a'"):
        configuration.predict(np.zeros((2, 1)))


def test_predict_accepts_numbers_stored_as_text_edge_case() -> None:
    configuration = ConcreteBaseConfiguration(
        model=lambda X: np.array(["1.5"] * len(X)), dataset=np.zeros((2, 1))
    )

    assert configuration.predict(np.zeros((2, 1)))["target"].tolist() == ["1.5", "1.5"]
