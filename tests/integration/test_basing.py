from __future__ import annotations

import numpy as np

from fgx.coring.configuring.basing import (
    BaseConfiguration,
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)


def test_basing_public_classes_are_importable() -> None:
    assert BaseConfiguration.__name__ == "BaseConfiguration"
    assert ClassificationBaseConfiguration.__name__ == "ClassificationBaseConfiguration"
    assert RegressionBaseConfiguration.__name__ == "RegressionBaseConfiguration"


def test_classification_and_regression_prediction_workflows() -> None:
    dataset = np.array([[1.0], [2.0], [3.0]])

    classification = ClassificationBaseConfiguration(
        model=lambda X: np.column_stack((X[:, 0], X[:, 0] + 10.0)),
        dataset=dataset,
    )
    regression = RegressionBaseConfiguration(
        model=lambda X: X[:, 0] * 5.0,
        dataset=dataset,
    )

    classification_predictions = classification.get_real_predictions()
    regression_predictions = regression.get_real_predictions()

    assert classification.classes() == ["class_0", "class_1"]
    np.testing.assert_array_equal(classification_predictions["class_0"], np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(
        classification_predictions["class_1"],
        np.array([11.0, 12.0, 13.0]),
    )
    assert regression.classes() == ["target"]
    np.testing.assert_array_equal(regression_predictions["target"], np.array([5.0, 10.0, 15.0]))


def test_classification_configuration_reads_estimator_classes() -> None:
    from sklearn.tree import DecisionTreeClassifier

    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    classifier = DecisionTreeClassifier(random_state=0).fit(
        features, ["low", "low", "high", "high"]
    )

    configuration = ClassificationBaseConfiguration(classifier.predict_proba, features)

    assert configuration.classes() == ["high", "low"]
    np.testing.assert_array_equal(configuration.get_real_predictions()["high"], [0, 0, 1, 1])
