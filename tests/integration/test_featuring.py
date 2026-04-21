from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    FeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality


def test_featuring_public_classes_are_importable() -> None:
    assert FeatureConfiguration.__name__ == "FeatureConfiguration"
    assert CategoricalFeatureConfiguration.__name__ == "CategoricalFeatureConfiguration"
    assert NumericalFeatureConfiguration.__name__ == "NumericalFeatureConfiguration"
    assert BinLimits.__name__ == "BinLimits"


def test_categorical_and_numerical_defaults_work_end_to_end() -> None:
    dataset = pd.DataFrame(
        {
            "color": ["red", "blue", "red", "green"],
            "age": [0.0, 2.0, 4.0, 6.0],
        }
    )
    locality = MarginalLocality.from_nbins(dataset[["age"]].to_numpy(), bins_per_dim=np.array([3]))

    categorical = CategoricalFeatureConfiguration.from_default(dataset, "color")
    numerical = NumericalFeatureConfiguration.from_default(dataset, "age", locality=locality)

    assert set(categorical.feature_values.tolist()) == {"red", "blue", "green"}
    np.testing.assert_allclose(numerical.feature_values, np.array([1.0, 3.0, 5.0]))
