from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.coring.ExplanationContext import ExplanationContext
from fgx.coring.FGXplanation import FGXplanation


def _explanation_context() -> ExplanationContext:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 5.0]})
    configuration_context = ConfigurationContext(
        base_configuration=RegressionBaseConfiguration(
            model=lambda X: X["x"].to_numpy(dtype=float) + X["y"].to_numpy(dtype=float),
            dataset=dataset,
        ),
        feature_configurations=[
            NumericalFeatureConfiguration("x", np.array([0.0, 1.0])),
        ],
    )
    return ExplanationContext(configuration_context)


@pytest.mark.parametrize("locality_name", ["marginal", "kernel", "uniform"])
def test_generate_supports_each_builtin_locality(locality_name: str) -> None:
    explanation_context = _explanation_context()

    explanation = explanation_context.generate(locality_name)

    assert isinstance(explanation, FGXplanation)
    assert explanation.predictions.shape() == explanation.localities.shape()
    assert explanation.predictions.grid() is explanation.localities.grid()
