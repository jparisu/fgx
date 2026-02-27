"""Dataset resources for examples, demos, and tests."""

from fgx.resourcing.dataseting.classification import (
    breast_cancer,
    iris,
    penguins,
    toy_classification_dataset,
)
from fgx.resourcing.dataseting.regression import (
    auto_mpg,
    bikes,
    california_housing,
    diabetes,
    toy_regression_dataset,
    wine_quality_red,
)

__all__ = [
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
