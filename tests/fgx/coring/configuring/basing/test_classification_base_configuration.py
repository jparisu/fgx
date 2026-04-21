from __future__ import annotations

import numpy as np
import pandas as pd

from fgx.coring.configuring.basing import ClassificationBaseConfiguration


def test_classes_infers_names_from_multi_column_model_output() -> None:
    dataset = np.array([[1.0], [2.0], [3.0]])
    configuration = ClassificationBaseConfiguration(
        model=lambda X: np.column_stack((X[:, 0], X[:, 0] * 2.0, X[:, 0] * 3.0)),
        dataset=dataset,
    )

    assert configuration.classes() == ["class_0", "class_1", "class_2"]


def test_classes_uses_explicit_class_names_when_provided() -> None:
    dataset = pd.DataFrame({"feature": [1.0, 2.0]})
    configuration = ClassificationBaseConfiguration(
        model=lambda X: np.column_stack((X["feature"].to_numpy(), X["feature"].to_numpy() + 1.0)),
        dataset=dataset,
        class_names=["negative", "positive"],
    )

    assert configuration.classes() == ["negative", "positive"]
