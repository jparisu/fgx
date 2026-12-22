from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx._validating import ReportSet, ValidationConfiguration
from fgx._validating.reporting import ClassificationReport, RegressionReport
from fgx._validating.resulting import ReportSet as ResultingReportSet
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import DeltaLocality, UniformLocality


def _regression_configuration(
    values: list[float],
    locality: UniformLocality,
    statistic: str,
    k: int,
    study_feature: str,
) -> ValidationConfiguration:
    dataset = pd.DataFrame({study_feature: values})
    base_configuration = RegressionBaseConfiguration(
        model=lambda X: X[study_feature].to_numpy(dtype=float),
        dataset=dataset,
    )
    return ValidationConfiguration(
        base_configuration=base_configuration,
        locality=locality,
        feature_configurations=[
            NumericalFeatureConfiguration(study_feature, np.asarray(values, dtype=float))
        ],
        k=k,
        statistic=statistic,
    )


def _classification_configuration() -> ValidationConfiguration:
    dataset = pd.DataFrame({"x": [0.0, 1.0]})
    base_configuration = ClassificationBaseConfiguration(
        model=lambda X: np.column_stack((1.0 - X["x"].to_numpy(), X["x"].to_numpy())),
        dataset=dataset,
        class_names=["neg", "pos"],
    )
    return ValidationConfiguration(
        base_configuration=base_configuration,
        locality=UniformLocality(),
        feature_configurations=[NumericalFeatureConfiguration("x", np.asarray([0.0, 1.0]))],
        k=2,
        statistic="mean",
    )


def _build_regression_report(
    value_shift: float,
    locality: UniformLocality,
    statistic: str,
    k: int,
    study_feature: str,
) -> RegressionReport:
    report = RegressionReport(
        _regression_configuration(
            values=[1.0, 2.0],
            locality=locality,
            statistic=statistic,
            k=k,
            study_feature=study_feature,
        )
    )
    report.add_point(
        explanation_value=1.0 + value_shift,
        actual_value=1.0,
        weight_sum=1.0,
        feature_coords={study_feature: 1.0},
    )
    report.add_point(
        explanation_value=2.0 + value_shift,
        actual_value=2.0,
        weight_sum=1.0,
        feature_coords={study_feature: 2.0},
    )
    return report


def test_report_set_public_imports_are_available() -> None:
    assert ReportSet is ResultingReportSet


def test_report_set_filter_returns_only_matching_reports() -> None:
    target_locality = UniformLocality()
    matching = _build_regression_report(
        value_shift=0.0,
        locality=target_locality,
        statistic="mean",
        k=2,
        study_feature="x1",
    )
    non_matching = _build_regression_report(
        value_shift=1.0,
        locality=target_locality,
        statistic="median",
        k=3,
        study_feature="x2",
    )
    report_set = ReportSet([matching, non_matching])

    filtered = report_set.filter(locality=target_locality, k=2, statistic="mean")

    assert len(filtered) == 1
    assert filtered.reports()[0] is matching


def test_report_set_filter_with_none_criteria_returns_all_reports() -> None:
    first = _build_regression_report(0.0, UniformLocality(), "mean", 2, "x1")
    second = _build_regression_report(0.5, UniformLocality(), "mean", 3, "x2")
    report_set = ReportSet([first, second])

    filtered = report_set.filter()

    assert len(filtered) == 2
    assert filtered.reports() == [first, second]


def test_report_set_filter_features_match_by_study_feature_name() -> None:
    report_x1 = _build_regression_report(0.0, UniformLocality(), "mean", 2, "x1")
    report_x2 = _build_regression_report(0.0, UniformLocality(), "mean", 2, "x2")
    report_set = ReportSet([report_x1, report_x2])

    filtered = report_set.filter(features=["x1"])

    assert len(filtered) == 1
    assert filtered.reports()[0] is report_x1


def test_report_set_query_rmse_returns_one_row_per_report() -> None:
    first = _build_regression_report(0.0, UniformLocality(), "mean", 2, "x1")
    second = _build_regression_report(1.0, UniformLocality(), "mean", 2, "x1")
    report_set = ReportSet([first, second])

    result = report_set.query(metric="rmse")

    assert len(result) == 2
    np.testing.assert_allclose(result["rmse"].to_numpy(dtype=float), np.asarray([0.0, 1.0]))


def test_report_set_query_rmse_grouped_by_locality_returns_one_row_per_group() -> None:
    shared_locality = UniformLocality()
    first = _build_regression_report(0.0, shared_locality, "mean", 2, "x1")
    second = _build_regression_report(1.0, shared_locality, "mean", 2, "x1")
    report_set = ReportSet([first, second])

    result = report_set.query(metric="rmse", groupby="locality")

    assert len(result) == 1
    assert "locality" in result.columns
    assert "rmse_mean" in result.columns
    assert "rmse_std" in result.columns
    assert result["rmse_mean"].iloc[0] == pytest.approx(0.5)


def test_report_set_query_grouped_by_locality_with_mixed_types_does_not_raise() -> None:
    uniform_report = _build_regression_report(0.0, UniformLocality(), "mean", 2, "x1")
    delta_report = _build_regression_report(1.0, DeltaLocality(), "mean", 2, "x1")
    report_set = ReportSet([uniform_report, delta_report])

    result = report_set.query(metric="rmse", groupby="locality")

    assert len(result) == 2


def test_report_set_query_raises_for_unknown_metric_name() -> None:
    report_set = ReportSet([_build_regression_report(0.0, UniformLocality(), "mean", 2, "x1")])

    with pytest.raises(ValueError, match="Unknown metric"):
        report_set.query(metric="not_a_metric")


def test_report_set_query_raises_for_incompatible_report_metric() -> None:
    report = ClassificationReport(_classification_configuration())
    report.add_point(
        explanation_value=np.asarray([0.8, 0.2]),
        actual_value=np.asarray([0.9, 0.1]),
        weight_sum=1.0,
        feature_coords={"x": 0.0},
    )
    report_set = ReportSet([report])

    with pytest.raises(ValueError, match="not compatible"):
        report_set.query(metric="rmse")
