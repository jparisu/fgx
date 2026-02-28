from __future__ import annotations

import numpy as np
import pytest

from fgx.coring.configuring.CoreConfiguration import CoreConfiguration
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.predicting.PredictionsContext import PredictionsContext
from fgx.mathing.dataholding.Grid import Grid
from fgx.mathing.dataholding.StackedHyperPlanes import StackedHyperPlanes


def test_fgxplanation_multi_output_getters(classification_core_configuration: CoreConfiguration) -> None:
    explanation = PredictionsContext(classification_core_configuration).get_explanation(
        grade=0,
        output_names=["neg", "pos"],
    )

    assert explanation.output_names() == ["neg", "pos"]
    assert explanation.n_outputs() == 2
    assert explanation.grid_dimension_names() == ["x"]
    assert explanation.sample_names() == ["sample_0", "sample_1"]
    assert explanation.get_locality_weights() is None

    neg_output = explanation.get_output("neg")
    pos_output = explanation.get_output(1)
    assert neg_output.n_planes() == 2
    assert pos_output.n_planes() == 2

    with pytest.raises(ValueError, match="output must be provided"):
        explanation.get_output()

    sample_plane = explanation.sample_hyperplane(sample="sample_0", output="neg")
    np.testing.assert_allclose(sample_plane.target, np.array([1.0, 0.9, 0.8]))

    datapoint = explanation.datapoint("sample_0")
    assert set(datapoint.keys()) == {"neg", "pos"}

    avg = explanation.averages()
    assert set(avg.keys()) == {"neg", "pos"}


def test_fgxplanation_validation_and_error_paths() -> None:
    grid = Grid(grid=[np.array([0.0, 1.0])], dimension_names=["x"])
    stacked_a = StackedHyperPlanes(base=grid, targets=[np.array([1.0, 2.0])], plane_names=["sample_0"])

    with pytest.raises(ValueError, match="at least one output"):
        FGXplanation(outputs={})

    with pytest.raises(ValueError, match="output_names length"):
        FGXplanation.from_stacked([stacked_a], output_names=["a", "b"])

    single = FGXplanation.from_stacked([stacked_a], output_names=["a"])
    assert single._resolve_output_name(None) == "a"

    wrong_weights = StackedHyperPlanes(base=grid, targets=[np.array([1.0, 1.0]), np.array([1.0, 1.0])])
    with pytest.raises(ValueError, match="sample count"):
        FGXplanation(outputs={"a": stacked_a}, locality_weights=wrong_weights)

    other_grid = Grid(grid=[np.array([0.0, 1.0, 2.0])], dimension_names=["x"])
    other = StackedHyperPlanes(base=other_grid, targets=[np.array([1.0, 2.0, 3.0])])
    with pytest.raises(ValueError, match="base grid shape"):
        FGXplanation._weighted_average(stacked_a, other)


def test_fgxplanation_average_with_and_without_locality(numeric_core_configuration: CoreConfiguration) -> None:
    raw = PredictionsContext(numeric_core_configuration).get_explanation(grade=0)
    np.testing.assert_allclose(raw.average_target(), np.array([15.0, 17.0, 19.0]))

    weights_grid = raw.grid()
    weights = StackedHyperPlanes(
        base=weights_grid,
        targets=[np.array([0.25, 0.25, 0.25]), np.array([0.75, 0.75, 0.75])],
        plane_names=["sample_0", "sample_1"],
    )
    weighted = FGXplanation(
        outputs={"prediction": raw.get_output("prediction")},
        grade=0,
        locality_weights=weights,
        locality_technique="custom",
    )

    assert weighted.has_locality()
    np.testing.assert_allclose(weighted.average_target(), np.array([17.5, 19.5, 21.5]))
