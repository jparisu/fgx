"""Backward-compatible exports for regression dataset resources."""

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
    "bikes",
    "california_housing",
    "diabetes",
    "wine_quality_red",
    "auto_mpg",
]
