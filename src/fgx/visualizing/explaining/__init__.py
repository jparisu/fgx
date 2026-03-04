"""Standard explanation-layout helpers for plotting backends."""

from fgx.visualizing.explaining.Std2DVisualization_matplotlib import (
    generate_default_double_figure_matplotlib,
)
from fgx.visualizing.explaining.Std2DVisualization_plotly import (
    generate_default_double_figure_plotly,
)
from fgx.visualizing.explaining.Std3DVisualization_matplotlib import (
    generate_default_figure_3d_matplotlib,
)
from fgx.visualizing.explaining.Std3DVisualization_plotly import (
    generate_default_figure_3d_plotly,
)

__all__ = [
    "generate_default_double_figure_matplotlib",
    "generate_default_double_figure_plotly",
    "generate_default_figure_3d_matplotlib",
    "generate_default_figure_3d_plotly",
]
