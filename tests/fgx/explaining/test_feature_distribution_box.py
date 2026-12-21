"""Unit tests for the FeatureDistributionBox KDE line."""

from __future__ import annotations

import numpy as np
import pytest

from fgx.explaining.FeatureDistributionBox import FeatureDistributionBox, _kde_curve
from fgx.mathing.distributing.sampling import KDEDistribution
from fgx.mathing.localiting.kerneling import Bandwidth, CyclicKernel, GaussianKernel
from fgx.visualizing.elementing.canvasing import MatplotlibCanvas

MONTHS = np.repeat(np.arange(1.0, 13.0), 5)


def test_kde_curve_default_uses_library_silverman_gaussian() -> None:
    data = np.array([0.0, 1.0, 1.5, 3.0, 4.0])
    expected_kernel = GaussianKernel(Bandwidth.from_silverman(data.reshape(-1, 1)))

    grid, density = _kde_curve(data, 0.0, 4.0, n_points=9)

    expected = KDEDistribution(data.reshape(-1, 1), expected_kernel).pdfs(np.asarray(grid))
    np.testing.assert_allclose(density, expected)


def test_kde_curve_uses_given_kernel() -> None:
    kernel = GaussianKernel(Bandwidth.from_value(0.25))

    grid, density = _kde_curve(np.array([0.0, 2.0]), -1.0, 3.0, n_points=5, kernel=kernel)

    expected = KDEDistribution(np.array([[0.0], [2.0]]), kernel).pdfs(np.asarray(grid))
    np.testing.assert_allclose(density, expected)


def test_kde_curve_cyclic_kernel_has_no_dip_at_the_ends() -> None:
    linear = GaussianKernel(Bandwidth.from_value(1.5))
    cyclic = CyclicKernel(linear, periods=[12.0])

    _, flat = _kde_curve(MONTHS, 1.0, 12.0, n_points=12, kernel=cyclic)
    _, dipped = _kde_curve(MONTHS, 1.0, 12.0, n_points=12, kernel=linear)

    # Uniform months on a cycle -> same density everywhere, JAN and DEC included.
    np.testing.assert_allclose(flat, flat[5], rtol=1e-3)
    assert dipped[0] < 0.8 * dipped[5]


def test_kde_curve_constant_data_falls_back_to_unit_bandwidth() -> None:
    grid, density = _kde_curve(np.array([2.0, 2.0, 2.0]), 1.0, 3.0, n_points=3)

    expected = GaussianKernel(Bandwidth.from_value(1.0)).locality(np.array([2.0]), np.array([2.0]))
    assert grid[1] == pytest.approx(2.0)
    assert density[1] == pytest.approx(expected)


def test_kde_curve_rejects_kernel_of_wrong_dimension() -> None:
    kernel = GaussianKernel(Bandwidth.from_diagonal(np.array([1.0, 1.0])))

    with pytest.raises(ValueError):
        _kde_curve(np.array([0.0, 1.0]), kernel=kernel)


def test_render_accepts_pdf_kernel_param() -> None:
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    canvas = MatplotlibCanvas(ax)
    kernel = CyclicKernel(GaussianKernel(Bandwidth.from_value(1.5)), periods=[12.0])

    FeatureDistributionBox().render(
        list(MONTHS), canvas, "matplotlib", params={"pdf": True, "pdf_kernel": kernel}
    )

    assert len(canvas.ax().lines) >= 1


# ---------------------------------------------------------------------------
# Categories, normalization-factor (K) units and NaN safety
# ---------------------------------------------------------------------------

from fgx.explaining.summarizing import FeatureKind  # noqa: E402


def _canvas() -> MatplotlibCanvas:
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    return MatplotlibCanvas(ax)


def _bar_heights(canvas: MatplotlibCanvas) -> list[float]:
    return [float(patch.get_height()) for patch in canvas.ax().patches]


def _line_y(canvas: MatplotlibCanvas) -> np.ndarray:
    return np.asarray(canvas.ax().lines[-1].get_ydata(), dtype=float)


def test_categories_param_orders_the_bars() -> None:
    canvas = _canvas()
    values = ["b", "a", "b", "c", "b"]
    FeatureDistributionBox().render(
        values,
        canvas,
        "matplotlib",
        feature_kind=FeatureKind.CATEGORICAL,
        params={"categories": ["c", "b", "a"]},
    )
    heights = [height for height in _bar_heights(canvas) if height > 0.0]
    assert heights == [1.0, 3.0, 1.0]  # c, b, a


def test_categories_default_to_sorted_observed_values() -> None:
    codes, edges = FeatureDistributionBox._as_numeric(
        ["z", "x", "y", "x"], FeatureKind.CATEGORICAL, "auto"
    )
    np.testing.assert_array_equal(codes, [2.0, 0.0, 1.0, 0.0])
    assert len(edges) == 2 * 3


def test_categories_drop_values_that_are_not_categories() -> None:
    codes, edges = FeatureDistributionBox._as_numeric(
        ["a", "zzz", "a"], FeatureKind.CATEGORICAL, "auto", 0.8, ["a", "b"]
    )
    np.testing.assert_array_equal(codes, [0.0, 0.0])
    assert edges == pytest.approx([-0.4, 0.4, 0.6, 1.4])


def test_reliability_relative_peak_reaches_tallest_bar() -> None:
    canvas = _canvas()
    data = [0.0, 0.1, 0.2, 1.0, 2.0]
    FeatureDistributionBox().render(
        data,
        canvas,
        "matplotlib",
        params={"bins": [0.0, 1.0, 2.0], "reliability": ([0.0, 1.0, 2.0], [0.5, 1.0, 0.25])},
    )
    assert float(_line_y(canvas).max()) == pytest.approx(3.0)  # tallest bar: 3 counts


def test_reliability_relative_with_density_bars_uses_the_drawn_heights() -> None:
    canvas = _canvas()
    data = [0.0, 0.1, 0.2, 1.0, 2.0]
    FeatureDistributionBox().render(
        data,
        canvas,
        "matplotlib",
        params={
            "bins": [0.0, 1.0, 2.0],
            "pdf": True,
            "reliability": ([0.0, 1.0], [1.0, 0.5]),
            "reliability_fill": False,
        },
    )
    # The KDE line is drawn first; the K line peak equals the tallest density bar.
    assert float(_line_y(canvas).max()) == pytest.approx(3.0 / 5.0)


def test_reliability_count_units_are_expected_bin_counts() -> None:
    canvas = _canvas()
    data = [0.0, 0.5, 1.0, 1.5, 1.5, 3.5]
    k_values = np.array([2.0, 4.0, 1.0])  # K ~= N p(x)
    FeatureDistributionBox().render(
        data,
        canvas,
        "matplotlib",
        params={
            "bins": [0.0, 1.0, 2.0, 4.0],  # widths 1, 1, 2
            "reliability": ([0.5, 1.5, 3.0], k_values),
            "reliability_units": "count",
            "reliability_fill": False,
        },
    )
    np.testing.assert_allclose(_line_y(canvas), [2.0, 4.0, 2.0])  # K times the bin width


def test_reliability_count_units_over_density_bars_are_densities() -> None:
    canvas = _canvas()
    data = [0.0, 0.5, 1.0, 1.5]
    FeatureDistributionBox().render(
        data,
        canvas,
        "matplotlib",
        params={
            "bins": [0.0, 1.0, 2.0],
            "pdf": True,
            "reliability": ([0.5, 1.5], [2.0, 4.0]),
            "reliability_units": "count",
            "reliability_fill": False,
        },
    )
    np.testing.assert_allclose(_line_y(canvas), [0.5, 1.0])  # K / N


def test_reliability_with_nan_values_keeps_finite_axis_range() -> None:
    canvas = _canvas()
    FeatureDistributionBox().render(
        [0.0, 1.0, 2.0],
        canvas,
        "matplotlib",
        params={"reliability": ([0.0, 1.0, 2.0], [np.nan, 1.0, np.nan])},
    )
    low, high = canvas.ax().get_ylim()
    assert np.isfinite(low) and np.isfinite(high) and high > 0.0


def test_invalid_reliability_units_raise() -> None:
    with pytest.raises(ValueError, match="reliability_units"):
        FeatureDistributionBox().render(
            [0.0, 1.0],
            _canvas(),
            "matplotlib",
            params={"reliability": ([0.0], [1.0]), "reliability_units": "percent"},
        )


@pytest.mark.plotly
def test_plotly_range_ignores_nan_reliability() -> None:
    go = pytest.importorskip("plotly.graph_objects")
    from fgx.visualizing.elementing.canvasing import PlotlyCanvas

    canvas = PlotlyCanvas(go.Figure())
    FeatureDistributionBox().render(
        [0.0, 1.0, 1.5, 2.0],
        canvas,
        "plotly",
        params={
            "bins": [0.0, 1.0, 2.0],
            "reliability": ([0.0, 1.0, 2.0], [np.nan, 4.0, 2.0]),
            "reliability_units": "count",
            "top_space_factor": 0.5,
        },
    )
    assert canvas.fig().layout.yaxis.range == (0.0, 8.0)  # max K line 4 x width 1, 50% headroom
