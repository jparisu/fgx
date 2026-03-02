from __future__ import annotations

import numpy as np

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.ExplanationContext import ExplanationContext
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.predicting.PredictionsContext import PredictionsContext


def test_fgxplanation_average_and_datapoint_helpers(numeric_core_configuration: CoreConfiguration) -> None:
    context = PredictionsContext(numeric_core_configuration)
    explanation = context.get_explanation(grade=0)

    assert isinstance(explanation, FGXplanation)
    assert explanation.n_outputs() == 1
    assert not explanation.has_locality()

    np.testing.assert_allclose(explanation.average_target(), np.array([15.0, 17.0, 19.0]))

    datapoint = explanation.datapoint_targets("sample_1")
    assert set(datapoint.keys()) == {"prediction"}
    np.testing.assert_allclose(datapoint["prediction"], np.array([20.0, 22.0, 24.0]))


def test_fgxplanation_weighted_average_with_locality(numeric_core_configuration: CoreConfiguration) -> None:
    explainer_context = ExplanationContext(numeric_core_configuration)
    weighted = explainer_context.predictions(locality_technique="uniform", grade=0)

    assert weighted.has_locality()
    np.testing.assert_allclose(weighted.average_target(), np.array([15.0, 17.0, 19.0]))
