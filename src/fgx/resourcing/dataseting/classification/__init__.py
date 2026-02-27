"""Classification dataset resources."""

from fgx.resourcing.dataseting.classification.breast_cancer import breast_cancer
from fgx.resourcing.dataseting.classification.iris import iris
from fgx.resourcing.dataseting.classification.penguins import penguins
from fgx.resourcing.dataseting.classification.toy_classification_dataset import toy_classification_dataset

__all__ = ["toy_classification_dataset", "iris", "penguins", "breast_cancer"]
