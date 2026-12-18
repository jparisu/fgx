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


def test_generate_pairs_predictions_with_studied_feature_kernel_weights() -> None:
    explanation_context = _explanation_context()
    kernel = explanation_context.locality_context.registry.get("kernel")

    explanation = explanation_context.generate("kernel")

    assert explanation.predictions[1, 2] == {"target": 6.0}
    assert explanation.localities[1, 2] == pytest.approx(
        kernel.locality(np.array([2.0]), np.array([1.0]))
    )


def test_generate_explains_a_dataset_with_string_columns() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "city": ["A", "B", "A"]})
    configuration_context = ConfigurationContext(
        RegressionBaseConfiguration(
            model=lambda X: X["x"].to_numpy(float) + (X["city"] == "B").to_numpy(float),
            dataset=dataset,
        ),
        [NumericalFeatureConfiguration("x", np.array([0.0, 2.0]))],
    )

    explanation = ExplanationContext(configuration_context).generate("kernel")

    assert explanation.predictions[1, 1] == {"target": 3.0}


def test_generate_with_no_studied_feature_uses_unit_weights_edge_case() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0]})
    configuration_context = ConfigurationContext(
        RegressionBaseConfiguration(model=lambda X: X["x"].to_numpy(float), dataset=dataset)
    )

    explanation = ExplanationContext(configuration_context).generate("kernel")

    np.testing.assert_array_equal(explanation.localities._values, [1.0, 1.0])


def test_generate_rejects_unknown_locality_names() -> None:
    with pytest.raises(KeyError):
        _explanation_context().generate("missing")


def test_construction_rejects_missing_values_in_studied_features() -> None:
    dataset = pd.DataFrame({"x": [0.0, np.nan], "y": [1.0, 3.0]})
    configuration_context = ConfigurationContext(
        RegressionBaseConfiguration(model=lambda X: np.zeros(len(X)), dataset=dataset),
        [NumericalFeatureConfiguration("x", np.array([0.0]))],
    )

    with pytest.raises(ValueError, match="'x'"):
        ExplanationContext(configuration_context)
