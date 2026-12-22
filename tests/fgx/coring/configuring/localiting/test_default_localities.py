from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring.featuring import (
    CategoricalFeatureConfiguration,
    NumericalFeatureConfiguration,
)
from fgx.coring.configuring.localiting import LocalityConfiguration, default_localities
from fgx.mathing.localiting import ProductLocality, UniformLocality
from fgx.mathing.localiting.kerneling import CyclicKernel, EpanechnikovKernel
from fgx.mathing.localiting.marginalizing import MarginalLocality


def _dataset() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {"x": rng.normal(size=40), "month": np.tile(np.arange(1.0, 11.0), 4), "c": ["A", "B"] * 20}
    )


def test_default_localities_are_the_pdp_mpdp_and_lpdp_localities() -> None:
    features = [NumericalFeatureConfiguration("x", [0.0])]

    localities = default_localities(_dataset(), features)

    assert list(localities) == ["uniform", "marginal", "kernel"]
    assert all(isinstance(value, LocalityConfiguration) for value in localities.values())
    assert isinstance(localities["uniform"].locality, UniformLocality)
    assert isinstance(localities["marginal"].locality, MarginalLocality)
    assert localities["kernel"].study_features == ("x",)


def test_default_localities_pass_the_options_to_the_kernel() -> None:
    dataset = _dataset()
    features = [
        NumericalFeatureConfiguration("month", [1.0]),
        CategoricalFeatureConfiguration.from_default(dataset, "c"),
    ]

    localities = default_localities(
        dataset, features, kernel=EpanechnikovKernel, periods={"month": 10}, smoothing=0.3
    )

    kernel = localities["kernel"].locality
    assert isinstance(kernel, ProductLocality)
    month, category = kernel.factors
    assert isinstance(month, CyclicKernel)
    assert type(month.kernel) is EpanechnikovKernel
    assert category.lambdas == (0.3,)


def test_default_localities_without_features_are_uniform_edge_case() -> None:
    localities = default_localities(_dataset(), [])

    assert all(isinstance(value.locality, UniformLocality) for value in localities.values())


def test_default_localities_reject_invalid_options() -> None:
    features = [NumericalFeatureConfiguration("x", [0.0])]

    with pytest.raises(ValueError, match="bandwidth_factor"):
        default_localities(_dataset(), features, bandwidth_factor=-1.0)
