from __future__ import annotations

import numpy as np
import pytest

from fgx.coring.FGXplanation import FGXplanation
from fgx.mathing.dataholding import Grid, HyperPlane
from fgx.mathing.distributing import Distribution


def _classification_explanation() -> FGXplanation:
    grid = Grid({"feature": np.array([0.0, 1.0]), "dataset_index": np.array([0, 1, 2])})
    predictions_values = np.empty(grid.shape(), dtype=object)
    localities_values = np.empty(grid.shape(), dtype=float)

    for feature_index in range(2):
        for dataset_index in range(3):
            predictions_values[feature_index, dataset_index] = {
                "negative": float(feature_index + dataset_index),
                "positive": float(feature_index + dataset_index + 10),
            }
            localities_values[feature_index, dataset_index] = 1.0 / (dataset_index + 1)

    predictions = HyperPlane(grid, predictions_values)
    localities = HyperPlane(grid, localities_values)
    return FGXplanation(predictions=predictions, localities=localities)


def test_predictions_and_localities_must_share_the_same_grid() -> None:
    shared_grid = Grid({"feature": np.array([0.0, 1.0]), "dataset_index": np.array([0, 1])})
    other_grid = Grid({"feature": np.array([0.0, 1.0]), "dataset_index": np.array([0, 1])})
    predictions = HyperPlane(shared_grid, np.empty(shared_grid.shape(), dtype=object))
    localities = HyperPlane(other_grid, np.ones(other_grid.shape()))

    with pytest.raises(ValueError):
        FGXplanation(predictions=predictions, localities=localities)


def test_predictions_and_localities_share_the_same_grid() -> None:
    explanation = _classification_explanation()

    assert explanation.predictions.grid() is explanation.localities.grid()


def test_for_point_drops_the_last_dimension() -> None:
    explanation = _classification_explanation()

    point_explanation = explanation.for_point(1)

    assert point_explanation.predictions.shape() == (2,)
    assert point_explanation.localities.shape() == (2,)


def test_for_class_returns_predictions_for_the_requested_label() -> None:
    explanation = _classification_explanation()

    class_explanation = explanation.for_class("positive")

    assert class_explanation.predictions.shape() == explanation.predictions.shape()
    assert class_explanation.predictions[1, 2] == 13.0
    assert class_explanation.localities.grid() is class_explanation.predictions.grid()


def test_distributions_returns_distribution_instances() -> None:
    grid = Grid({"feature": np.array([0.0, 1.0]), "dataset_index": np.array([0, 1, 2])})
    predictions = HyperPlane(grid, np.array([[0.0, 1.0, 2.0], [2.0, 3.0, 4.0]], dtype=float))
    localities = HyperPlane(grid, np.array([[1.0, 0.5, 0.25], [1.0, 0.5, 0.25]], dtype=float))
    explanation = FGXplanation(predictions=predictions, localities=localities)

    distributions = explanation.distributions("weighted_kde")

    assert distributions.shape() == (2,)
    assert isinstance(distributions[0], Distribution)
    assert isinstance(distributions[1], Distribution)


def test_histogram_distribution_is_not_degenerate_single_bin() -> None:
    # Regression test: the histogram locality must build multiple bins so the
    # density reflects where the predictions cluster instead of being flat.
    grid = Grid({"feature": np.array([0.0]), "dataset_index": np.arange(6)})
    predictions = HyperPlane(grid, np.array([[0.0, 0.0, 0.0, 0.0, 10.0, 10.0]], dtype=float))
    localities = HyperPlane(grid, np.ones(grid.shape(), dtype=float))
    explanation = FGXplanation(predictions=predictions, localities=localities)

    distribution = explanation.distributions("histogram")[0]

    # Dense region has positive density; the empty middle region does not.
    assert distribution.pdf(np.array([0.0])) > 0.0
    assert distribution.pdf(np.array([0.0])) > distribution.pdf(np.array([5.0]))
