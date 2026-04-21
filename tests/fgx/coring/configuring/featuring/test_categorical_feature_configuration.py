from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.featuring import CategoricalFeatureConfiguration


def test_from_default_returns_unique_values_covering_all_categories() -> None:
    dataset = pd.DataFrame({"color": ["red", "blue", "red", "green", "blue"]})

    configuration = CategoricalFeatureConfiguration.from_default(dataset, "color")

    assert configuration.study_feature == "color"
    assert len(configuration.feature_values) == 3
    assert set(configuration.feature_values.tolist()) == {"red", "blue", "green"}


def test_from_default_preserves_single_unique_value_edge_case() -> None:
    dataset = pd.DataFrame({"flag": ["yes", "yes", "yes"]})

    configuration = CategoricalFeatureConfiguration.from_default(dataset, "flag")

    np.testing.assert_array_equal(configuration.feature_values, np.array(["yes"], dtype=object))


def test_from_default_rejects_missing_feature() -> None:
    dataset = pd.DataFrame({"color": ["red", "blue"]})

    with pytest.raises(ValueError, match="missing"):
        CategoricalFeatureConfiguration.from_default(dataset, "missing")


def test_from_default_rejects_nan_values() -> None:
    dataset = pd.DataFrame({"color": ["red", np.nan, "blue"]})

    with pytest.raises(ValueError, match="NaN"):
        CategoricalFeatureConfiguration.from_default(dataset, "color")
