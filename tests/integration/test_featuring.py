from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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


def test_feature_defaults_follow_the_paper_grid_and_kernel_parameters() -> None:
    dataset = pd.DataFrame(
        {
            "month": [1, 3, 6, 9, 12],
            "island": ["Dream", "Biscoe", "Dream", "Torgersen", "Biscoe"],
        }
    )

    month = NumericalFeatureConfiguration.from_default(dataset, "month", n_points=12, period=12)
    island = CategoricalFeatureConfiguration.from_default(dataset, "island", smoothing=1.0 / 6.0)

    np.testing.assert_allclose(month.feature_values, np.arange(1.0, 13.0))
    assert month.period == 12.0
    assert island.feature_values.tolist() == ["Biscoe", "Dream", "Torgersen"]
    assert island.smoothing == pytest.approx(1.0 / 6.0)
    np.testing.assert_array_equal(island.encode(dataset["island"]), [1.0, 0.0, 1.0, 2.0, 0.0])
