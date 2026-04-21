from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)


def _base_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [10.0, 20.0],
            "income": [100.0, 200.0],
            "city": ["A", "B"],
        }
    )


def _base_configuration() -> RegressionBaseConfiguration:
    dataset = _base_dataset()
    return RegressionBaseConfiguration(
        model=lambda X: X["age"].to_numpy(dtype=float) + X["income"].to_numpy(dtype=float),
        dataset=dataset,
    )


def test_features_to_study_preserves_feature_configuration_order() -> None:
    context = ConfigurationContext(
        base_configuration=_base_configuration(),
        feature_configurations=[
            CategoricalFeatureConfiguration("city", np.array(["A", "B"], dtype=object)),
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
        ],
    )

    assert context.features_to_study() == ["city", "age"]


def test_non_study_features_are_complement_in_base_feature_order() -> None:
    context = ConfigurationContext(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("income", np.array([50.0, 75.0])),
            CategoricalFeatureConfiguration("city", np.array(["A"], dtype=object)),
        ],
    )

    assert context.non_study_features() == ["age"]


def test_virtual_dataframe_row_count_matches_grid_product_times_dataset_size() -> None:
    context = ConfigurationContext(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0, 7.0])),
        ],
    )

    virtual = context.virtual_dataframe()

    assert len(virtual) == 2 * 3 * len(_base_dataset())


def test_virtual_dataframe_preserves_non_study_feature_values_per_original_row() -> None:
    context = ConfigurationContext(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0])),
        ],
    )

    virtual = context.virtual_dataframe()
    original_city_values = _base_dataset()["city"].to_list()

    for start in range(0, len(virtual), len(original_city_values)):
        assert virtual.iloc[start : start + len(original_city_values)]["city"].to_list() == (
            original_city_values
        )


def test_get_grid_shape_matches_feature_value_lengths_plus_dataset_size() -> None:
    context = ConfigurationContext(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0, 7.0])),
        ],
    )

    grid = context.get_grid()

    assert grid.shape() == (2, 3, len(_base_dataset()))


def test_get_grid_axis_keys_match_features_plus_dataset_index_axis() -> None:
    context = ConfigurationContext(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            CategoricalFeatureConfiguration("city", np.array(["A", "B"], dtype=object)),
        ],
    )

    grid = context.get_grid()

    assert grid.keys() == ("age", "city", "dataset_index")


def test_get_grid_predictions_shape_aligns_with_grid_shape() -> None:
    context = ConfigurationContext(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0])),
        ],
    )

    predictions = context.get_grid_predictions()

    assert predictions.shape() == context.get_grid().shape()
    assert predictions[1, 1, 0] == {"target": 7.0}


def test_single_study_feature_edge_case() -> None:
    context = ConfigurationContext(
        base_configuration=_base_configuration(),
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0, 2.0])),
        ],
    )

    assert context.features_to_study() == ["age"]
    assert context.get_grid().shape() == (3, len(_base_dataset()))


def test_all_dataset_features_as_study_features_edge_case() -> None:
    dataset = pd.DataFrame(
        {
            "age": [10.0, 20.0],
            "income": [100.0, 200.0],
        }
    )
    base_configuration = RegressionBaseConfiguration(
        model=lambda X: X["age"].to_numpy(dtype=float) + X["income"].to_numpy(dtype=float),
        dataset=dataset,
    )
    context = ConfigurationContext(
        base_configuration=base_configuration,
        feature_configurations=[
            NumericalFeatureConfiguration("age", np.array([0.0, 1.0])),
            NumericalFeatureConfiguration("income", np.array([5.0, 6.0])),
        ],
    )

    assert context.non_study_features() == []
    assert list(context.virtual_dataframe().columns) == ["age", "income"]


def test_constructor_rejects_feature_not_present_in_base_configuration() -> None:
    with pytest.raises(ValueError, match="missing"):
        ConfigurationContext(
            base_configuration=_base_configuration(),
            feature_configurations=[
                NumericalFeatureConfiguration("missing", np.array([0.0, 1.0])),
            ],
        )
