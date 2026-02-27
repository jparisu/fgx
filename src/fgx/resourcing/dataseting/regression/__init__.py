"""Regression dataset resources."""

from fgx.resourcing.dataseting.regression.auto_mpg import auto_mpg
from fgx.resourcing.dataseting.regression.bikes import bikes
from fgx.resourcing.dataseting.regression.california_housing import california_housing
from fgx.resourcing.dataseting.regression.diabetes import diabetes
from fgx.resourcing.dataseting.regression.toy_regression_dataset import toy_regression_dataset
from fgx.resourcing.dataseting.regression.wine_quality_red import wine_quality_red

__all__ = [
    "toy_regression_dataset",
    "bikes",
    "california_housing",
    "diabetes",
    "wine_quality_red",
    "auto_mpg",
]
