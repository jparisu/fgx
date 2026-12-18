from __future__ import annotations

import numpy as np
import pandas as pd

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
    import pytest

    configuration = ClassificationBaseConfiguration(
        lambda X: np.full((len(X), 3), 1.0 / 3.0), np.zeros((2, 1)), class_names=["a", "b"]
    )

    with pytest.raises(ValueError, match="3 columns"):
        configuration.predict(np.zeros((2, 1)))
