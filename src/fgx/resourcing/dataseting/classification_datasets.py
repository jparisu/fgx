"""Backward-compatible exports for classification dataset resources."""

from fgx.resourcing.dataseting.classification import (
    breast_cancer,
    iris,
    penguins,
    toy_classification_dataset,
)

__all__ = ["toy_classification_dataset", "iris", "penguins", "breast_cancer"]
