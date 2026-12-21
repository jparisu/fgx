from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)


def test_configuration_context_is_importable_from_public_module() -> None:
    assert ExplanationConfiguration.__name__ == "ExplanationConfiguration"


def test_configuring_end_to_end_virtual_dataset_and_predictions_workflow() -> None:
    dataset = pd.DataFrame(
        {
            "age": [10.0, 20.0],
            "income": [100.0, 200.0],
            "city": ["A", "B"],
        }
    )
    base_configuration = RegressionBaseConfiguration(
        model=lambda X: X["age"].to_numpy(dtype=float) - X["income"].to_numpy(dtype=float),
        dataset=dataset,
    )
    context = ExplanationConfiguration(
        base_configuration=base_configuration,
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 5.0])),
            CategoricalFeatureConfiguration("city", np.array(["X", "Y"], dtype=object)),
        ],
    )

    virtual = context.virtual_dataframe()
    grid = context.get_grid()
    predictions = context.get_grid_predictions()

    assert len(virtual) == 2 * 2 * len(dataset)
    assert grid.keys() == ("age", "city", "dataset_index")
    assert predictions.shape() == (2, 2, len(dataset))
    assert predictions[1, 0, 1] == {"target": -195.0}


def test_configuration_context_defaults_and_cached_grid_for_a_string_dataset() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0, 4.0], "label": ["a", "b", "c"]})
    base = RegressionBaseConfiguration(model=lambda X: X["x"].to_numpy(float), dataset=dataset)

    empty = ExplanationConfiguration(base)
    studied = ExplanationConfiguration(
        base, [NumericalFeatureConfiguration.from_default(dataset, "x")]
    )

    assert empty.get_grid().shape() == (3,)
    assert studied.get_grid() is studied.get_grid()
    assert studied.get_grid().shape() == (100, 3)
    assert studied.virtual_dataframe()["label"].tolist()[:3] == ["a", "b", "c"]
    assert studied.get_grid_predictions()[99, 0] == {"target": 4.0}
