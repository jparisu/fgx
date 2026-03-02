from __future__ import annotations

import numpy as np

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.ExplanationContext import ExplanationContext
from fgx.coring.FGXplanation import FGXplanation


def test_explainer_context_predictions_effects_accumulated(numeric_core_configuration: CoreConfiguration) -> None:
    context = ExplanationContext(numeric_core_configuration)

    predictions = context.predictions(locality_technique="uniform", grade=0)
    assert isinstance(predictions, FGXplanation)
    np.testing.assert_allclose(predictions.average_target(), np.array([15.0, 17.0, 19.0]))

    effects = context.effects(locality_technique="uniform")
    assert isinstance(effects, FGXplanation)
    np.testing.assert_allclose(effects.average_target(), np.array([2.0, 2.0, 2.0]))

    accumulated = context.accumulated(reference_point=np.array([1.0]), locality_technique="uniform")
    assert isinstance(accumulated, FGXplanation)
    np.testing.assert_allclose(accumulated.average_target(), np.array([-2.0, 0.0, 2.0]))


def test_explainer_context_prediction_cache(numeric_core_configuration: CoreConfiguration) -> None:
    context = ExplanationContext(numeric_core_configuration)
    p1 = context.predictions(locality_technique="uniform", grade=0)
    p2 = context.predictions(locality_technique="__uniform__", grade=0)
    assert p1 is p2


def test_explainer_context_raw_prediction_result(numeric_core_configuration: CoreConfiguration) -> None:
    context = ExplanationContext(numeric_core_configuration)
    result = context.raw_prediction_result(grade=0)
    assert isinstance(result, FGXplanation)
    np.testing.assert_allclose(result.sample_target("sample_1"), np.array([20.0, 22.0, 24.0]))
