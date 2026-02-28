"""Standard explanation-layout helpers for plotting backends."""

from fgx.visualizing.explaining.Std2DVisualization_matplotlib import (
    generate_default_double_figure_matplotlib,
)
from fgx.visualizing.explaining.Std2DVisualization_plotly import (
    generate_default_double_figure_plotly,
)

__all__ = [
    "generate_default_double_figure_matplotlib",
    "generate_default_double_figure_plotly",
]
