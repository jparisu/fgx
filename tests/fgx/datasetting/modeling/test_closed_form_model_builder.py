from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas import DataFrame

from fgx.datasetting.modeling import ClosedFormModelBuilder, ModelBuilder
from fgx.datasetting.synthetic_scenarios import toy_regression_model


def _frame() -> DataFrame:
    return DataFrame({"x1": [0.0, np.pi / 2.0], "x2": [1.0, -1.0]})


def test_closed_form_builder_wraps_the_function() -> None:
    builder = ClosedFormModelBuilder(toy_regression_model)

    builder.fit(_frame(), pd.Series([1.0, 0.0]), problem_type="regression")

    np.testing.assert_allclose(builder.prediction_callable()(_frame()), [1.0, 0.0])
    assert builder.model() is toy_regression_model


def test_closed_form_builder_returns_class_name_copies() -> None:
    builder = ClosedFormModelBuilder(lambda X: np.ones((len(X), 2)), class_names=["a", "b"])
    names = builder.class_names()
    assert names is not None
    names.append("c")

    assert builder.class_names() == ["a", "b"]


def test_closed_form_builder_without_class_names() -> None:
    assert ClosedFormModelBuilder(toy_regression_model).class_names() is None


def test_model_builder_default_model_is_the_prediction_callable() -> None:
    class Minimal(ModelBuilder):
        def fit(self, X: DataFrame, y: pd.Series, *, problem_type: str) -> ModelBuilder:
            return self

        def prediction_callable(self):  # type: ignore[no-untyped-def]
            return toy_regression_model

        def class_names(self) -> list[str] | None:
            return None

    assert Minimal().model() is toy_regression_model


def test_closed_form_builder_rejects_scalar_output() -> None:
    builder = ClosedFormModelBuilder(lambda X: np.float64(1.0))  # type: ignore[arg-type,return-value]

    with pytest.raises(ValueError, match="array-like"):
        builder.fit(_frame(), pd.Series([0.0, 0.0]), problem_type="regression")


def test_closed_form_builder_rejects_unknown_problem_type() -> None:
    with pytest.raises(ValueError, match="problem_type"):
        ClosedFormModelBuilder(toy_regression_model).fit(
            _frame(), pd.Series([0.0, 0.0]), problem_type="ranking"
        )
