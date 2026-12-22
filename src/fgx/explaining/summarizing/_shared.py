"""Value objects of the summaries, and the name of the dataset axis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

DATASET_AXIS_KEY = "dataset_index"
"""Key of the dataset axis, the last axis of every explanation grid."""


def default_class(class_names: list[str]) -> str:
    """Return the class drawn when no class is selected.

    A binary classifier draws its second class, the positive one of
    scikit-learn (``classes_`` sorted, e.g. ``[0, 1]`` or ``["no", "yes"]``);
    any other classifier draws its first class.

    Args:
        class_names: The class names in model output order (at least one).

    Returns:
        The default class name.
    """
    return class_names[1] if len(class_names) == 2 else class_names[0]


class FeatureKind(Enum):
    """Kind of a study feature, used to choose continuous vs discrete rendering."""

    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"


@dataclass(frozen=True, eq=False)
class Curve:
    """A single ``(x, y)`` series.

    Attributes:
        x: Study-feature values.
        y: One aggregated value per ``x``.
    """

    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True, eq=False)
class ICEBundle:
    """Per-instance curves over a shared ``x`` with their locality weights.

    Attributes:
        x: Study-feature values (shared by every curve).
        curves: Array of shape ``(n_instances, len(x))``; one prediction curve
            per dataset instance.
        weights: Array of shape ``(n_instances, len(x))`` with locality weights
            normalized to ``[0, 1]`` (global maximum maps to ``1``); used for
            per-line opacity.
    """

    x: np.ndarray
    curves: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True, eq=False)
class Band:
    """A lower/upper envelope over a shared ``x``.

    Attributes:
        x: Study-feature values.
        lower: Lower envelope, one value per ``x``.
        upper: Upper envelope, one value per ``x``.
    """

    x: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
