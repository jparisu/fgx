"""External resources used by fgx examples and tests."""

from fgx.resourcing.dataseting import (
    auto_mpg,
    bikes,
    breast_cancer,
    california_housing,
    diabetes,
    iris,
    penguins,
    toy_classification_dataset,
    toy_regression_dataset,
    wine_quality_red,
)
from fgx.resourcing.modeling import DummyClassificationModel, DummyRegressionModel

__all__ = [
    "DummyRegressionModel",
    "DummyClassificationModel",
    "toy_regression_dataset",
    "toy_classification_dataset",
    "bikes",
    "california_housing",
    "diabetes",
    "wine_quality_red",
    "auto_mpg",
    "iris",
    "penguins",
    "breast_cancer",
]
