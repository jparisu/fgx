from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fgx._validating import ValidationConfiguration, ValidationRunner, ValidationSuite
from fgx._validating.reporting import ClassificationReport, RegressionReport, Report
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.mathing.localiting import Locality, UniformLocality


def _regression_base_configuration(values: list[float]) -> RegressionBaseConfiguration:
    dataset = pd.DataFrame({"x": values})
    return RegressionBaseConfiguration(
        model=lambda X: X["x"].to_numpy(dtype=float),
        dataset=dataset,
    )


def _regression_configuration(
    values: list[float], locality: Locality | Any, k: int = -1
) -> ValidationConfiguration:
    return ValidationConfiguration(
        base_configuration=_regression_base_configuration(values),
        locality=locality,
        feature_configurations=[NumericalFeatureConfiguration("x", np.array(values, dtype=float))],
        k=k,
        statistic="mean",
    )


def test_validation_runner_run_returns_regression_report_with_loo_points() -> None:
    configuration = _regression_configuration([1.0, 2.0, 3.0], UniformLocality())
    suite = ValidationSuite(_configurations=[configuration])

    reports = ValidationRunner().run(suite)

    assert len(reports) == 1
    assert isinstance(reports[0], RegressionReport)
    assert reports[0].n_points == 3


def test_validation_runner_resolves_locality_factory_per_fold() -> None:
    seen_train_sizes: list[int] = []

    def locality_factory(base_configuration: RegressionBaseConfiguration) -> Locality:
        seen_train_sizes.append(len(base_configuration.dataset))
        return UniformLocality()

    configuration = _regression_configuration([1.0, 2.0, 3.0, 4.0], locality_factory)

    ValidationRunner().run(ValidationSuite(_configurations=[configuration]))

    assert len(seen_train_sizes) == 4
    assert seen_train_sizes == [3, 3, 3, 3]


def test_validation_runner_rebuilds_the_explanation_configuration_for_each_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed_contexts: list[ExplanationConfiguration] = []
    original_context = ExplanationConfiguration

    class TrackingExplanationConfiguration(ExplanationConfiguration):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            constructed_contexts.append(self)

    runner_module = importlib.import_module("fgx._validating.ValidationRunner")
    monkeypatch.setattr(
        runner_module,
        "ExplanationConfiguration",
        TrackingExplanationConfiguration,
        raising=False,
    )

    configuration = _regression_configuration([1.0, 2.0, 3.0, 4.0], UniformLocality())
    ValidationRunner().run(ValidationSuite(_configurations=[configuration]))

    assert len(constructed_contexts) == 4
    assert len({id(context) for context in constructed_contexts}) == 4
    assert original_context is not TrackingExplanationConfiguration


def test_report_errors_matches_explanation_minus_actual_elementwise() -> None:
    report = RegressionReport(_regression_configuration([1.0, 2.0], UniformLocality(), k=2))
    report.add_point(
        explanation_value=3.0, actual_value=1.5, weight_sum=2.0, feature_coords={"x": 1.0}
    )
    report.add_point(
        explanation_value=4.0, actual_value=2.5, weight_sum=2.0, feature_coords={"x": 2.0}
    )

    np.testing.assert_allclose(
        report.errors(),
        report.explanation_values() - report.actual_values(),
    )


def test_report_save_load_round_trip_preserves_data(tmp_path: Path) -> None:
    report = RegressionReport(_regression_configuration([1.0, 2.0], UniformLocality(), k=2))
    report.add_point(
        explanation_value=1.25,
        actual_value=1.0,
        weight_sum=4.0,
        feature_coords={"x": 1.0},
    )
    report.add_point(
        explanation_value=2.5,
        actual_value=2.0,
        weight_sum=5.0,
        feature_coords={"x": 2.0},
    )

    destination = tmp_path / "fold_report.npz"
    report.save(destination)
    loaded = Report.load(destination)

    assert isinstance(loaded, RegressionReport)
    np.testing.assert_allclose(loaded.explanation_values(), report.explanation_values())
    np.testing.assert_allclose(loaded.actual_values(), report.actual_values())
    np.testing.assert_allclose(loaded.weight_sums(), report.weight_sums())
    np.testing.assert_allclose(loaded.feature_coords("x"), report.feature_coords("x"))


def test_regression_report_mae_and_rmse_match_manual_reference() -> None:
    report = RegressionReport(_regression_configuration([1.0, 2.0, 3.0], UniformLocality(), k=3))
    report.add_point(
        explanation_value=1.5, actual_value=1.0, weight_sum=1.0, feature_coords={"x": 1.0}
    )
    report.add_point(
        explanation_value=1.0, actual_value=2.0, weight_sum=1.0, feature_coords={"x": 2.0}
    )
    report.add_point(
        explanation_value=4.0, actual_value=3.0, weight_sum=1.0, feature_coords={"x": 3.0}
    )

    assert report.mae() == pytest.approx((0.5 + 1.0 + 1.0) / 3.0)
    assert report.rmse() == pytest.approx(np.sqrt((0.25 + 1.0 + 1.0) / 3.0))


def test_validation_runner_stores_mean_baseline_values_in_report() -> None:
    configuration = _regression_configuration([1.0, 2.0, 3.0], UniformLocality())

    reports = ValidationRunner().run(ValidationSuite(_configurations=[configuration]))
    report = reports[0]

    assert report.mean_baseline_values().size == report.n_points


def test_validation_runner_stores_nn_baseline_values_for_each_k() -> None:
    configuration = ValidationConfiguration(
        base_configuration=_regression_base_configuration([1.0, 2.0, 3.0]),
        locality=UniformLocality(),
        feature_configurations=[NumericalFeatureConfiguration("x", np.array([1.0, 2.0, 3.0]))],
        k=-1,
        statistic="mean",
        nn_k_values=(1, 2),
    )

    reports = ValidationRunner().run(ValidationSuite(_configurations=[configuration]))
    report = reports[0]

    assert report.nn_baseline_values(1).size == report.n_points
    assert report.nn_baseline_values(2).size == report.n_points


def test_regression_report_mean_baseline_mae_returns_zero_for_constant_prediction() -> None:
    values = [2.0, 2.0, 2.0]
    configuration = _regression_configuration(values, UniformLocality(), k=3)
    report = RegressionReport(configuration)
    mean_pred = 2.0
    for v in values:
        report.add_point(
            explanation_value=v,
            actual_value=v,
            weight_sum=1.0,
            feature_coords={"x": v},
            mean_baseline_value=mean_pred,
        )

    assert report.mean_baseline_mae() == pytest.approx(0.0)
    assert report.mean_baseline_rmse() == pytest.approx(0.0)


def test_regression_report_mean_baseline_mae_matches_manual_reference() -> None:
    configuration = _regression_configuration([1.0, 3.0], UniformLocality(), k=2)
    report = RegressionReport(configuration)
    # training mean prediction = 2.0; actuals = 1.0 and 3.0 → errors = 1.0 each
    report.add_point(
        explanation_value=1.0,
        actual_value=1.0,
        weight_sum=1.0,
        feature_coords={"x": 1.0},
        mean_baseline_value=2.0,
    )
    report.add_point(
        explanation_value=3.0,
        actual_value=3.0,
        weight_sum=1.0,
        feature_coords={"x": 3.0},
        mean_baseline_value=2.0,
    )

    assert report.mean_baseline_mae() == pytest.approx(1.0)
    assert report.mean_baseline_rmse() == pytest.approx(1.0)


def test_regression_report_nn_baseline_mae_matches_manual_reference() -> None:
    configuration = _regression_configuration([1.0, 3.0], UniformLocality(), k=2)
    report = RegressionReport(configuration)
    # nn prediction = 1.5 for both points; actuals = 1.0 and 3.0 → errors = 0.5 and 1.5
    report.add_point(
        explanation_value=1.0,
        actual_value=1.0,
        weight_sum=1.0,
        feature_coords={"x": 1.0},
        nn_baseline_values={1: 1.5},
    )
    report.add_point(
        explanation_value=3.0,
        actual_value=3.0,
        weight_sum=1.0,
        feature_coords={"x": 3.0},
        nn_baseline_values={1: 1.5},
    )

    assert report.nn_baseline_mae(k=1) == pytest.approx(1.0)
    assert report.nn_baseline_rmse(k=1) == pytest.approx(np.sqrt((0.25 + 2.25) / 2.0))


def test_regression_report_baseline_metrics_return_zero_for_empty_report() -> None:
    report = RegressionReport(_regression_configuration([1.0, 2.0], UniformLocality()))

    assert report.mean_baseline_mae() == pytest.approx(0.0)
    assert report.mean_baseline_rmse() == pytest.approx(0.0)
    assert report.nn_baseline_mae() == pytest.approx(0.0)
    assert report.nn_baseline_rmse() == pytest.approx(0.0)


def test_report_save_load_round_trip_preserves_baselines(tmp_path: Path) -> None:
    report = RegressionReport(_regression_configuration([1.0, 2.0], UniformLocality(), k=2))
    report.add_point(
        explanation_value=1.0,
        actual_value=1.0,
        weight_sum=1.0,
        feature_coords={"x": 1.0},
        mean_baseline_value=1.5,
        nn_baseline_values={1: 1.2},
    )
    report.add_point(
        explanation_value=2.0,
        actual_value=2.0,
        weight_sum=1.0,
        feature_coords={"x": 2.0},
        mean_baseline_value=1.5,
        nn_baseline_values={1: 1.8},
    )

    destination = tmp_path / "baseline_report.npz"
    report.save(destination)
    loaded = Report.load(destination)

    np.testing.assert_allclose(loaded.mean_baseline_values(), report.mean_baseline_values())
    np.testing.assert_allclose(loaded.nn_baseline_values(1), report.nn_baseline_values(1))


def test_classification_report_accuracy_matches_known_reference() -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0]})
    base_configuration = ClassificationBaseConfiguration(
        model=lambda X: np.column_stack((1.0 - X["x"].to_numpy(), X["x"].to_numpy())),
        dataset=dataset,
        class_names=["neg", "pos"],
    )
    configuration = ValidationConfiguration(
        base_configuration=base_configuration,
        locality=UniformLocality(),
        feature_configurations=[NumericalFeatureConfiguration("x", np.array([0.0, 1.0]))],
        k=2,
        statistic="mean",
    )

    report = ClassificationReport(configuration)
    report.add_point(
        explanation_value=np.array([0.8, 0.2]),
        actual_value=np.array([0.9, 0.1]),
        weight_sum=1.0,
        feature_coords={"x": 0.0},
    )
    report.add_point(
        explanation_value=np.array([0.4, 0.6]),
        actual_value=np.array([0.3, 0.7]),
        weight_sum=1.0,
        feature_coords={"x": 1.0},
    )
    report.add_point(
        explanation_value=np.array([0.7, 0.3]),
        actual_value=np.array([0.2, 0.8]),
        weight_sum=1.0,
        feature_coords={"x": 1.0},
    )

    assert report.accuracy() == pytest.approx(2.0 / 3.0)


# --- pickle-free persistence ---


def test_saved_report_loads_without_pickle(tmp_path: Path) -> None:
    report = RegressionReport(_regression_configuration([1.0, 2.0], UniformLocality(), k=2))
    report.add_point(
        explanation_value=1.0,
        actual_value=1.5,
        weight_sum=2.0,
        feature_coords={"x": np.float64(1.0)},
        mean_baseline_value=1.2,
        nn_baseline_values={1: 1.1, 3: 1.3},
    )
    destination = tmp_path / "report.npz"
    report.save(destination)

    with np.load(destination, allow_pickle=False) as raw:
        for key in raw.files:
            assert raw[key].dtype != object, key

    loaded = Report.load(destination)
    np.testing.assert_allclose(loaded.nn_baseline_values(3), [1.3])
    assert loaded.feature_coords("x").tolist() == [1.0]


def test_classification_report_round_trip_keeps_probability_vectors(tmp_path: Path) -> None:
    dataset = pd.DataFrame({"x": [0.0, 1.0], "kind": [0.0, 1.0]})
    base_configuration = ClassificationBaseConfiguration(
        model=lambda X: np.column_stack((1.0 - X["x"].to_numpy(), X["x"].to_numpy())),
        dataset=dataset,
        class_names=["neg", "pos"],
    )
    configuration = ValidationConfiguration(
        base_configuration=base_configuration,
        locality=UniformLocality(),
        feature_configurations=[NumericalFeatureConfiguration("x", np.array([0.0, 1.0]))],
        k=2,
        statistic="mean",
    )
    report = ClassificationReport(configuration)
    report.add_point(
        explanation_value=np.array([0.8, 0.2]),
        actual_value=np.array([0.9, 0.1]),
        weight_sum=1.0,
        feature_coords={"x": 0.0, "label": "first"},
        mean_baseline_value=np.array([0.5, 0.5]),
    )
    destination = tmp_path / "classification.npz"
    report.save(destination)

    loaded = Report.load(destination)

    assert isinstance(loaded, ClassificationReport)
    assert loaded.configuration.base_configuration.classes() == ["neg", "pos"]
    np.testing.assert_allclose(loaded.explanation_values(), [[0.8, 0.2]])
    np.testing.assert_allclose(loaded.mean_baseline_values(), [[0.5, 0.5]])
    assert loaded.feature_coords("label").tolist() == ["first"]
    assert loaded.accuracy() == pytest.approx(1.0)


def test_empty_report_round_trip(tmp_path: Path) -> None:
    report = RegressionReport(_regression_configuration([1.0, 2.0], UniformLocality()))
    destination = tmp_path / "empty.npz"
    report.save(destination)

    loaded = Report.load(destination)

    assert loaded.n_points == 0
    assert loaded.configuration.k == -1


def _save_legacy_report(path: Path) -> None:
    """Write a report the way fgx < 1.0 did, with Python-object arrays."""
    np.savez(
        path,
        report_type=np.asarray("RegressionReport"),
        configuration_kind=np.asarray("regression"),
        class_names=np.asarray(["target"], dtype=object),
        feature_names=np.asarray(["x"], dtype=object),
        k=np.asarray(2),
        statistic=np.asarray("mean"),
        explanation_values=np.asarray([1.0, 2.0], dtype=object),
        actual_values=np.asarray([1.5, 2.5], dtype=object),
        weight_sums=np.asarray([1.0, 1.0]),
        feature_coords=np.asarray([{"x": 1.0}, {"x": 2.0}], dtype=object),
        mean_baseline_values=np.asarray([2.0, 2.0], dtype=object),
        nn_k_list=np.asarray([1]),
        nn_baseline_k1=np.asarray([1.2, 2.2], dtype=object),
    )


def test_legacy_report_requires_explicit_allow_pickle(tmp_path: Path) -> None:
    destination = tmp_path / "legacy.npz"
    _save_legacy_report(destination)

    with pytest.raises(ValueError, match="allow_pickle=True"):
        Report.load(destination)


def test_legacy_report_loads_with_allow_pickle(tmp_path: Path) -> None:
    destination = tmp_path / "legacy.npz"
    _save_legacy_report(destination)

    loaded = Report.load(destination, allow_pickle=True)

    np.testing.assert_allclose(loaded.explanation_values(), [1.0, 2.0])
    np.testing.assert_allclose(loaded.nn_baseline_values(1), [1.2, 2.2])
    assert loaded.feature_coords("x").tolist() == [1.0, 2.0]


def test_load_rejects_unknown_report_type(tmp_path: Path) -> None:
    destination = tmp_path / "unknown.npz"
    report = RegressionReport(_regression_configuration([1.0, 2.0], UniformLocality()))
    report.save(destination)
    with np.load(destination) as raw:
        content = {key: raw[key] for key in raw.files}
    content["report_type"] = np.asarray("SurvivalReport")
    np.savez(destination, **content)

    with pytest.raises(ValueError, match="Unsupported report type"):
        Report.load(destination)
