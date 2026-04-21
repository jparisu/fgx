from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import ClassificationBaseConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.distributing import Distribution


def test_full_coring_workflow_with_marginal_locality() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 5.0]})
    configuration_context = ConfigurationContext(
        base_configuration=ClassificationBaseConfiguration(
            model=lambda X: np.column_stack(
                (
                    X["x"].to_numpy(dtype=float),
                    X["x"].to_numpy(dtype=float) + X["y"].to_numpy(dtype=float),
                )
            ),
            dataset=dataset,
        ),
        feature_configurations=[
            NumericalFeatureConfiguration("x", np.array([0.0, 1.0])),
        ],
    )
    explanation_context = ExplanationContext(configuration_context)

    explanation = explanation_context.generate("marginal")
    point_explanation = explanation.for_point(0)
    class_explanation = explanation.for_class("class_1")
    distributions = class_explanation.distributions("weighted_histogram")

    assert explanation.predictions.shape() == (2, 3)
    assert explanation.localities.shape() == (2, 3)
    assert point_explanation.predictions.shape() == (2,)
    assert class_explanation.predictions[1, 2] == 6.0
    assert distributions.shape() == (2,)
    assert isinstance(distributions[0], Distribution)
