from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from fgx.interfacing import FeatureExplainerInterface, FeatureVisualizationStyles
from fgx.resourcing.modeling.DummyRegressionModel import DummyRegressionModel


def _build_regression_fixture() -> tuple[pd.DataFrame, DummyRegressionModel]:
    df_x = pd.DataFrame(
        {
            "x": np.linspace(-1.0, 1.0, 30),
            "z": np.linspace(1.0, 2.0, 30),
        }
    )
    model = DummyRegressionModel(
        model_prediction=lambda x: 2.0 * x["x"].to_numpy(dtype=float) + x["z"].to_numpy(dtype=float)
    )
    return df_x, model


def test_visualize_feature_default_matplotlib_panel() -> None:
    df_x, model = _build_regression_fixture()
    interface = FeatureExplainerInterface.from_regression(dataset=df_x, model=model)

    panel = interface.visualize_feature(feature="x", backend="matplotlib")

    assert panel.backend == "matplotlib"
    assert panel.data.pdp_curve is not None
    assert panel.data.ice_curves is not None
    assert panel.data.ale_curve is not None
    assert panel.data.x_values.shape[0] == 50
    assert len(panel.figure().axes) == 2

    plt.close(panel.figure())


def test_visualize_feature_plotly_with_kernel_override_and_style_override() -> None:
    df_x, model = _build_regression_fixture()
    interface = FeatureExplainerInterface.from_regression(dataset=df_x, model=model)

    panel = interface.visualize_feature(
        feature="x",
        backend="plotly",
        techniques=("pdp", "ale"),
        n_feature_values=40,
        kernel="triangular",
        kernel_bandwidth=0.2,
        pdp_locality="kernel",
        ale_locality="kernel",
        pdp_params={"color": "green"},
    )

    assert panel.backend == "plotly"
    assert panel.data.ice_curves is None
    assert panel.data.pdp_curve is not None
    assert panel.data.ale_curve is not None
    assert len(panel.figure().data) == 3  # PDP + ALE + distribution histogram


def test_compute_feature_data_with_registered_kernel_locality() -> None:
    df_x, model = _build_regression_fixture()
    interface = FeatureExplainerInterface.from_regression(dataset=df_x, model=model)
    interface.register_kernel_locality(name="my_kernel", kernel="uniform", bandwidth=0.3, aliases=("mk",))

    data = interface.compute_feature_data(
        feature="x",
        techniques=("pdp",),
        pdp_locality="mk",
    )

    assert data.pdp_curve is not None
    assert data.pdp_curve.shape == data.x_values.shape


def test_visualization_style_clone_returns_independent_objects() -> None:
    styles = FeatureVisualizationStyles()
    cloned = styles.clone()

    assert cloned is not styles
    assert cloned.pdp is not styles.pdp
    assert cloned.ice is not styles.ice
    assert cloned.ale is not styles.ale
    assert cloned.distribution is not styles.distribution

