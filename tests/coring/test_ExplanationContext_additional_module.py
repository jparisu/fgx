from __future__ import annotations

import numpy as np
import pytest

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.ExplanationContext import ExplanationContext
from fgx.mathing.localiting.locality import UniformLocality


def test_explainer_context_getters_and_locality_helpers(numeric_core_configuration: CoreConfiguration) -> None:
    context = ExplanationContext(numeric_core_configuration)

    assert context.get_configuration() is numeric_core_configuration
    assert context.get_predictions_context() is not None
    assert context.get_locality_context() is not None

    names = set(context.localities())
    assert "uniform" in names

    weights = context.locality_weights("uniform")
    assert weights.n_planes() == 2


def test_explainer_context_classification_output_names(
    classification_core_configuration: CoreConfiguration,
) -> None:
    context = ExplanationContext(classification_core_configuration)
    assert context.is_classification_context() is True
    assert context.is_regression_context() is False
    assert context.classes() == ["neg", "pos"]
    assert context._default_output_names() == ["neg", "pos"]
    raw = context.raw_prediction_result(grade=0)
    assert raw.output_names() == ["neg", "pos"]


def test_explainer_context_register_locality_and_accumulated_validation(
    numeric_core_configuration: CoreConfiguration,
) -> None:
    context = ExplanationContext(numeric_core_configuration)
    assert context.is_classification_context() is False
    assert context.is_regression_context() is True
    with pytest.raises(ValueError, match="only available for classification"):
        _ = context.classes()

    context.register_locality(locality=UniformLocality(), name="my_uniform", aliases=["mu"])  # cache invalidation path
    preds = context.predictions(locality_technique="mu")
    np.testing.assert_allclose(preds.average_target(), np.array([15.0, 17.0, 19.0]))
    direct = context._predictions_for_locality(context.get_locality("mu"), grade=0)
    np.testing.assert_allclose(direct.average_target(), np.array([15.0, 17.0, 19.0]))
    context._clear_caches()

    with pytest.raises(ValueError, match="reference_point dimension"):
        context.accumulated(reference_point=np.array([1.0, 2.0]), locality_technique="uniform")
