from __future__ import annotations

import numpy as np

from fgx.visualizing.dataplotting.d2.derivating import WeightedColorWidthLine_DP2, WeightedWidthLine_DP2


def test_weighted_width_line_defaults_to_zero_weight_baseline() -> None:
    plotter = WeightedWidthLine_DP2(
        x=np.asarray([1.0, 2.0, 3.0, 4.0], dtype=float),
        y=np.asarray([0.5, 0.75, 1.0, 1.25], dtype=float),
        weights=np.asarray([2.0, 3.0, 5.0], dtype=float),
        params={"color": "darkgreen", "linewidth": 4.0},
    )

    np.testing.assert_allclose(plotter.segment_widths, np.asarray([1.6, 2.4, 4.0], dtype=float))
    assert float(np.min(plotter.segment_widths)) > 0.0


def test_weighted_color_width_line_defaults_to_zero_weight_baseline() -> None:
    plotter = WeightedColorWidthLine_DP2(
        x=np.asarray([1.0, 2.0, 3.0, 4.0], dtype=float),
        y=np.asarray([0.2, 0.4, 0.6, 0.8], dtype=float),
        weights=np.asarray([1.0, 2.0, 4.0], dtype=float),
        params={"color": "navy", "linewidth": 3.0},
    )

    np.testing.assert_allclose(plotter.segment_widths, np.asarray([0.75, 1.5, 3.0], dtype=float))
    assert float(np.min(plotter.segment_widths)) > 0.0
