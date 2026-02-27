"""Breast cancer classification dataset."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.datasets import load_breast_cancer

from fgx.resourcing.dataseting._shared import validate_use_columns

DEFAULT_BREAST_CANCER_COLUMNS: tuple[str, ...] = (
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "label",
)


def breast_cancer(use_columns: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load Breast Cancer Wisconsin data with string labels.

    Args:
        use_columns: Selected feature and target columns. Must include
            ``label``.

    Returns:
        ``(X, y)`` where ``y`` has labels ``malignant``/``benign``.
    """
    selected_columns = validate_use_columns(use_columns, DEFAULT_BREAST_CANCER_COLUMNS, "label")

    dataset = load_breast_cancer(as_frame=True)
    dataframe = dataset.frame.copy()
    dataframe["label"] = dataframe["target"].map({0: "malignant", 1: "benign"})
    dataframe = dataframe.drop(columns=["target"])
    dataframe = dataframe[selected_columns]

    x_frame = dataframe.drop(columns=["label"])
    y_series = dataframe["label"]
    return x_frame, y_series
