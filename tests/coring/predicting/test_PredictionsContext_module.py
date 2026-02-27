from __future__ import annotations

import numpy as np

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.predicting.PredictionsContext import PredictionsContext


def test_predictions_context_grade_outputs_and_cache(numeric_core_configuration: CoreConfiguration) -> None:
    context = PredictionsContext(numeric_core_configuration)

    grade0 = context.get_predictions(grade=0)
    grade0_cached = context.get_predictions(grade=0)
    assert grade0 is grade0_cached

    grade1 = context.get_predictions(grade=1)
    np.testing.assert_allclose(grade1[0].targets[0], np.array([2.0, 2.0, 2.0]))
    np.testing.assert_allclose(grade1[0].targets[1], np.array([2.0, 2.0, 2.0]))

    grade2 = context.get_predictions(grade=2)
    np.testing.assert_allclose(grade2[0].targets[0], np.zeros(3))
    np.testing.assert_allclose(grade2[0].targets[1], np.zeros(3))


def test_predictions_context_get_explanation(numeric_core_configuration: CoreConfiguration) -> None:
    context = PredictionsContext(numeric_core_configuration)

    explanation = context.get_explanation(grade=0)
    assert isinstance(explanation, FGXplanation)
    assert explanation.output_names() == ["prediction"]
    assert explanation.grid_dimension_names() == ["x"]
    assert explanation.n_samples() == 2
    np.testing.assert_allclose(explanation.sample_target("sample_0"), np.array([10.0, 12.0, 14.0]))


def test_predictions_context_classification_explanation(classification_core_configuration: CoreConfiguration) -> None:
    context = PredictionsContext(classification_core_configuration)

    explanation = context.get_explanation(grade=0, output_names=["neg", "pos"])
    assert explanation.output_names() == ["neg", "pos"]
    np.testing.assert_allclose(explanation.sample_target(sample="sample_0", output="neg"), np.array([1.0, 0.9, 0.8]))
    np.testing.assert_allclose(explanation.sample_target(sample="sample_0", output="pos"), np.array([0.0, 0.1, 0.2]))
