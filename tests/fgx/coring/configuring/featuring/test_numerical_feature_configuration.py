from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting.marginalizing import MarginalLocality


def test_from_default_with_silverman_default_spans_feature_range() -> None:
    dataset = pd.DataFrame({"age": [10.0, 20.0, 30.0, 40.0, 50.0]})

    configuration = NumericalFeatureConfiguration.from_default(dataset, "age")

    assert configuration.study_feature == "age"
    assert configuration.feature_values.ndim == 1
    assert configuration.feature_values.size >= 1
    assert float(configuration.feature_values.min()) >= float(dataset["age"].min())
    assert float(configuration.feature_values.max()) <= float(dataset["age"].max())
    assert np.all(np.diff(configuration.feature_values) > 0.0)


def test_from_default_with_explicit_n_bins_matches_requested_count() -> None:
    dataset = pd.DataFrame({"age": [0.0, 2.0, 4.0, 6.0, 8.0]})

    configuration = NumericalFeatureConfiguration.from_default(dataset, "age", n_bins=4)

    assert configuration.feature_values.size == 4
    np.testing.assert_allclose(configuration.feature_values, np.array([1.0, 3.0, 5.0, 7.0]))


def test_from_default_with_locality_uses_feature_specific_bin_midpoints() -> None:
    dataset = pd.DataFrame(
        {
            "age": [0.0, 2.0, 4.0, 6.0],
            "income": [10.0, 20.0, 30.0, 40.0],
        }
    )
    locality = MarginalLocality.from_nbins(dataset.to_numpy(), bins_per_dim=np.array([3, 2]))

    configuration = NumericalFeatureConfiguration.from_default(
        dataset,
        "age",
        locality=locality,
    )

    np.testing.assert_allclose(configuration.feature_values, np.array([1.0, 3.0, 5.0]))


def test_from_default_rejects_missing_feature() -> None:
    dataset = pd.DataFrame({"age": [10.0, 20.0, 30.0]})

    with pytest.raises(ValueError, match="missing"):
        NumericalFeatureConfiguration.from_default(dataset, "missing")


def test_from_default_rejects_nan_values() -> None:
    dataset = pd.DataFrame({"age": [10.0, np.nan, 30.0]})

    with pytest.raises(ValueError, match="NaN"):
        NumericalFeatureConfiguration.from_default(dataset, "age")
