from __future__ import annotations

import numpy as np
import pytest

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.predicting.PredictionsContext import PredictionsContext


def test_predictions_context_additional_methods(numeric_core_configuration: CoreConfiguration) -> None:
    context = PredictionsContext(numeric_core_configuration)
    assert context.get_configuration() is numeric_core_configuration

    with pytest.raises(ValueError, match="grade"):
        context.get_predictions(grade=-1)

    zeros = PredictionsContext._derive_target(np.array([1.0]), [np.array([0.0])])
    np.testing.assert_allclose(zeros, np.array([0.0]))

    derived = context._derive_stacked(context.get_predictions(grade=0)[0])
    np.testing.assert_allclose(derived.targets[0], np.array([2.0, 2.0, 2.0]))


def test_predictions_context_not_implemented_for_categorical(
    categorical_core_configuration: CoreConfiguration,
) -> None:
    context = PredictionsContext(categorical_core_configuration)
    with pytest.raises(NotImplementedError, match="numeric study features"):
        context.get_predictions(grade=1)


@pytest.mark.parametrize("axis_values", [np.array(["a", "b"], dtype=object)])
def test_predictions_context_non_numeric_derivative_error(axis_values: np.ndarray) -> None:
    with pytest.raises(NotImplementedError, match="numeric"):
        PredictionsContext._derive_target(np.array([1.0, 2.0]), [axis_values])
