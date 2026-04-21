from __future__ import annotations

import numpy as np

from fgx.coring.configuring.basing import RegressionBaseConfiguration


def test_regression_classes_returns_target() -> None:
    dataset = np.array([[1.0], [2.0]])
    configuration = RegressionBaseConfiguration(
        model=lambda X: X[:, 0] * 2.0,
        dataset=dataset,
    )

    assert configuration.classes() == ["target"]
