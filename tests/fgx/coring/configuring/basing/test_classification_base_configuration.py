from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.basing import ClassificationBaseConfiguration


def test_classes_infers_names_from_multi_column_model_output() -> None:
    dataset = np.array([[1.0], [2.0], [3.0]])
    configuration = ClassificationBaseConfiguration(
        model=lambda X: np.column_stack((X[:, 0], X[:, 0] * 2.0, X[:, 0] * 3.0)),
        dataset=dataset,
    )

    assert configuration.classes() == ["class_0", "class_1", "class_2"]


def test_classes_uses_explicit_class_names_when_provided() -> None:
    dataset = pd.DataFrame({"feature": [1.0, 2.0]})
    configuration = ClassificationBaseConfiguration(
        model=lambda X: np.column_stack((X["feature"].to_numpy(), X["feature"].to_numpy() + 1.0)),
        dataset=dataset,
        class_names=["negative", "positive"],
    )

    assert configuration.classes() == ["negative", "positive"]


def _fitted_classifier(labels: np.ndarray):
    from sklearn.linear_model import LogisticRegression

    features = np.linspace(0.0, 1.0, labels.size).reshape(-1, 1)
    return features, LogisticRegression().fit(features, labels)


def test_classes_infers_names_from_a_fitted_estimator_bound_method() -> None:
    features, classifier = _fitted_classifier(np.array(["Adelie", "Gentoo", "Chinstrap"] * 4))

    configuration = ClassificationBaseConfiguration(classifier.predict_proba, features)

    assert configuration.classes() == ["Adelie", "Chinstrap", "Gentoo"]


def test_classes_converts_numeric_estimator_labels_to_strings() -> None:
    features, classifier = _fitted_classifier(np.array([0, 1] * 5))

    configuration = ClassificationBaseConfiguration(classifier.predict_proba, features)

    assert configuration.classes() == ["0", "1"]
    assert list(configuration.predict(features).keys()) == ["0", "1"]


def test_classes_falls_back_when_estimator_labels_do_not_match_the_output_edge_case() -> None:
    features, classifier = _fitted_classifier(np.array([0, 1] * 5))

    configuration = ClassificationBaseConfiguration(classifier.decision_function, features)

    assert configuration.classes() == ["class_0"]


def test_classes_explicit_names_take_precedence_over_the_estimator() -> None:
    features, classifier = _fitted_classifier(np.array([0, 1] * 5))

    configuration = ClassificationBaseConfiguration(
        classifier.predict_proba, features, class_names=["no", "yes"]
    )

    assert configuration.classes() == ["no", "yes"]


def test_classes_ignores_owners_whose_classes_attribute_raises() -> None:
    class Broken:
        @property
        def classes_(self) -> np.ndarray:
            raise AttributeError("not fitted")

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.full((len(X), 2), 0.5)

    configuration = ClassificationBaseConfiguration(Broken().predict_proba, np.zeros((3, 1)))

    assert configuration.classes() == ["class_0", "class_1"]


def test_classes_ignores_duplicated_estimator_labels() -> None:
    class Ambiguous:
        classes_ = np.array([1, "1"], dtype=object)

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.full((len(X), 2), 0.5)

    configuration = ClassificationBaseConfiguration(Ambiguous().predict_proba, np.zeros((3, 1)))

    assert configuration.classes() == ["class_0", "class_1"]


def test_predict_rejects_outputs_that_do_not_match_explicit_class_names() -> None:
    configuration = ClassificationBaseConfiguration(
        lambda X: np.full((len(X), 3), 1.0 / 3.0), np.zeros((2, 1)), class_names=["a", "b"]
    )

    with pytest.raises(ValueError, match="3 columns"):
        configuration.predict(np.zeros((2, 1)))


def test_predict_accepts_integer_and_boolean_scores() -> None:
    configuration = ClassificationBaseConfiguration(
        lambda X: np.column_stack((np.zeros(len(X), dtype=int), np.ones(len(X), dtype=bool))),
        np.zeros((2, 1)),
    )

    predictions = configuration.predict(np.zeros((2, 1)))

    assert configuration.classes() == ["class_0", "class_1"]
    np.testing.assert_array_equal(predictions["class_1"], np.array([True, True]))


def test_predict_accepts_object_arrays_of_numbers() -> None:
    configuration = ClassificationBaseConfiguration(
        lambda X: np.full((len(X), 2), 0.5, dtype=object), np.zeros((3, 1))
    )

    predictions = configuration.predict(np.zeros((3, 1)))

    np.testing.assert_array_equal(predictions["class_0"], np.full(3, 0.5))


def test_predict_on_an_empty_input_accepts_string_dtype_edge_case() -> None:
    configuration = ClassificationBaseConfiguration(
        lambda X: np.array(["yes"] * len(X)), np.zeros((2, 1)), class_names=["yes"]
    )

    predictions = configuration.predict(np.zeros((0, 1)))

    assert predictions["yes"].size == 0


def test_predict_rejects_predicted_labels() -> None:
    features, classifier = _fitted_classifier(np.array(["no", "yes"] * 5))
    configuration = ClassificationBaseConfiguration(classifier.predict, features)

    with pytest.raises(TypeError, match=r"non-numeric values such as '(no|yes)'.*predict_proba"):
        configuration.predict(features)


def test_predict_rejects_labels_before_checking_explicit_class_names() -> None:
    configuration = ClassificationBaseConfiguration(
        lambda X: np.array(["no", "yes"])[np.arange(len(X)) % 2],
        np.zeros((4, 1)),
        class_names=["no", "yes"],
    )

    with pytest.raises(TypeError, match="predict_proba"):
        configuration.predict(np.zeros((4, 1)))


def test_classes_inference_rejects_predicted_labels() -> None:
    configuration = ClassificationBaseConfiguration(
        lambda X: np.array(["a"] * len(X), dtype=object), np.zeros((2, 1))
    )

    with pytest.raises(TypeError, match="non-numeric values such as 'a'"):
        configuration.classes()
