"""Shared fixtures of the fgx._applying tests."""

from __future__ import annotations

from collections.abc import Callable
from types import MappingProxyType
from typing import Any

import pytest

from fgx._applying import _shared

TablePlanFactory = Callable[..., _shared.TablePlan]
RunPlanFactory = Callable[..., _shared.RunPlan]


@pytest.fixture(autouse=True)
def _close_figures():  # type: ignore[no-untyped-def]
    """Close any matplotlib figures a test left open."""
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


def make_table_plan(**changes: Any) -> _shared.TablePlan:
    values: dict[str, Any] = {
        "dataset": "bike_sharing",
        "dataset_takes_rng": False,
        "table_path": "data.csv",
        "drop_columns": (),
        "target": "cnt",
        "drops_missing_target": False,
        "sample_rows": None,
        "integer_target": False,
        "problem_type": "regression",
        "dataset_name": "bike_sharing",
        "class_names": None,
        "categorical_columns": ("season", "yr"),
        "numeric_categorical": ("yr",),
        "cyclic_columns": MappingProxyType({"mnth": 12.0}),
        "credit": "",
    }
    values.update(changes)
    return _shared.TablePlan(**values)


def make_run_plan(**changes: Any) -> _shared.RunPlan:
    values: dict[str, Any] = {
        "seed": 0,
        "table": make_table_plan(),
        "model": "random_forest",
        "scale_numeric": None,
        "model_parameters": {},
        "test_size": 0.3,
        "missing": "impute",
        "explain_split": "test",
        "explain_rows": None,
        "features": ("temp", "season", "mnth"),
        "techniques": ("PDP", "l-PDP"),
        "categorical_smoothing": 0.1,
        "grid_size": 50,
        "kernel": "gaussian",
        "bandwidth_factor": 1.0,
        "class_name": None,
        "distribution": True,
        "width": None,
        "height": None,
        "format": "png",
        "dpi": 110,
        "figure_path": "figure.png",
    }
    values.update(changes)
    return _shared.RunPlan(**values)


@pytest.fixture
def table_plan() -> TablePlanFactory:
    """Return a factory of bike-sharing-like table plans; keywords change fields."""
    return make_table_plan


@pytest.fixture
def run_plan() -> RunPlanFactory:
    """Return a factory of run plans; keywords change fields."""
    return make_run_plan
