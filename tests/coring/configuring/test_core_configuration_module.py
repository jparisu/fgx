from __future__ import annotations

import numpy as np

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes


def test_core_configuration_grid_and_predictions(numeric_core_configuration: CoreConfiguration) -> None:
    configuration = numeric_core_configuration

    grid = configuration.get_grid()
    assert grid.shape() == (3,)

    grid_df = configuration.get_grid_dataframe()
    assert grid_df.shape == (6, 2)
    assert list(grid_df.columns) == ["x", "z"]

    predictions = configuration.get_grid_predictions()
    assert len(predictions) == 1
    assert isinstance(predictions[0], StackedHyperPlanes)
    assert predictions[0].n_planes() == 2

    np.testing.assert_allclose(predictions[0].targets[0], np.array([10.0, 12.0, 14.0]))
    np.testing.assert_allclose(predictions[0].targets[1], np.array([20.0, 22.0, 24.0]))


def test_core_configuration_predict_with_modifications(numeric_core_configuration: CoreConfiguration) -> None:
    modified_predictions = numeric_core_configuration.predict_with_modifications(point=np.array([1.0]))
    assert len(modified_predictions) == 1
    np.testing.assert_allclose(modified_predictions[0], np.array([12.0, 22.0]))
