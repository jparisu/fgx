# Visualizing

The `fgx.visualizing` package builds figures through a single, backend-agnostic
API. The same element objects render onto either a **matplotlib** axes or a
**plotly** figure, so you can switch backends without rewriting plotting code.

## Concepts

- **Canvas** — a thin wrapper around an axes/figure you already created. You own
  figure creation; the canvas only offers `save` and `show`.
    - `MatplotlibCanvas(ax)` wraps a `matplotlib.axes.Axes`.
    - `PlotlyCanvas(fig)` wraps a `plotly.graph_objects.Figure`.
- **DataPlotter** — an element that holds fixed data (a point, line, area, …)
  and knows how to draw itself with `render_matplotlib(canvas)` or
  `render_plotly(canvas)`.
- **DataPlotterParameter** — the visual styling for an element. Every attribute
  defaults to `None` (meaning "not set"), and each backend fills its own
  defaults for unset attributes. Colors use `fgx.visualizing.Color`.

## Quick start

```python
import matplotlib.pyplot as plt

from fgx.visualizing import Color, Line, LineParameter, MatplotlibCanvas

fig, ax = plt.subplots()
canvas = MatplotlibCanvas(ax)

line = Line(
    x=[0, 1, 2, 3],
    y=[0, 1, 0, 1],
    params=LineParameter(color=Color.from_name("red"), linewidth=2.0, linestyle="--"),
)
line.render_matplotlib(canvas)
canvas.save("line.png")
```

The identical element renders to plotly by swapping the canvas:

```python
import plotly.graph_objects as go

from fgx.visualizing import PlotlyCanvas

canvas = PlotlyCanvas(go.Figure())
line.render_plotly(canvas)  # linestyle '--' is mapped to plotly dash automatically
canvas.save("line.png")     # static export uses kaleido
```

## Parameter resolution

You may attach default styling at construction and override it per render call.
Call-site params take priority; any attribute left `None` falls back to the
element's stored params:

```python
from fgx.visualizing import Point, PointParameter

point = Point(1.0, 2.0, PointParameter(color=Color.from_name("blue"), size=6.0))

# Override only the color for this render; size falls back to 6.0.
point.render_matplotlib(canvas, {"color": Color.from_name("green")})
```

Params can be given as a `DataPlotterParameter` instance or as a plain `dict`
(aliases such as `c` for `color` are resolved).

## Available elements

| Submodule       | Elements                                                        |
| --------------- | --------------------------------------------------------------- |
| `pointing`      | `Point`, `Scatter`, `ErrorBar`                                   |
| `lining`        | `Line`, `WeightedWidthLine`, `WeightedOpacityLine`              |
| `spanning`      | `Area`, `AreaUnderCurve`, `AreaBetweenCurve`, `StackedArea`     |
| `histograming`  | `Histogram`, `StackedHistogram`                                 |
| `boxing`        | `BoxPlot`, `ViolinPlot`                                          |
| `grouping`      | `Empty`, `Collection`                                            |

Use `Collection` to render several elements onto one canvas in order; a
call-site param override is forwarded to every contained element:

```python
from fgx.visualizing import Collection, Scatter

figure = Collection([
    Line([0, 1, 2], [0, 1, 0]),
    Scatter([0, 1, 2], [0, 1, 0]),
])
figure.render_matplotlib(canvas)
```

!!! note "Weighted lines and plotly"
    `WeightedWidthLine` and `WeightedOpacityLine` render one plotly trace per
    segment, which is expensive for very large arrays. The matplotlib backend
    uses a single efficient `LineCollection`.

`BoxPlot` and `ViolinPlot` accept an optional `position` (and `width`) so several
can be placed side by side; the derived `GroupedDistributionPlot` uses this to
draw grouped box/violin clusters:

```python
from fgx.visualizing import GroupedDistributionPlot

GroupedDistributionPlot(
    group_labels=["A", "B"],
    series_labels=["c0", "c1"],
    data=[[[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]], [[0.2, 0.3], [0.5, 0.6]]],
    kind="violin",  # or "box"
).render_matplotlib(canvas)
```

`StackedHistogram` accepts optional per-sample `weights` (one array per series);
bar heights then sum the weights instead of counting samples, which is how the
categorical class-density row normalizes each category to a `[0, 1]` composition.

## 3D surfacing

The `surfacing` submodule adds backend-agnostic **3D** drawing for ridgeline
plots: a row of parallel filled areas standing along one axis, plus a ground
scatter and line. It reuses the same `Color`, parameter classes, and `Canvas`
wrappers as the 2D layers; only the geometry is 3D.

| Element               | Purpose                                                        |
| --------------------- | -------------------------------------------------------------- |
| `SurfaceFigureBuilder`| Creates a single 3D scene (matplotlib `Axes3D` / plotly scene) and returns a `Canvas`; also sets axis labels and a title. |
| `RidgeArea`           | A filled area between a curve and a baseline standing at a fixed position along the ridge (x) axis, in the `(y, z)` plane. Styled with `AreaParameter`. |
| `Line3D`              | A polyline in 3D (`LineParameter`); used for ridge outlines and the dashed ground line. |
| `Scatter3D`           | A 3D point cloud (`ScatterParameter`); used for the ground scatter. |
| `RidgelinePlot`       | Composite: one palette-colored `RidgeArea` (+ outline) per position, plus optional ground scatter and line. |

```python
import numpy as np

from fgx.visualizing import RidgelinePlot, SurfaceFigureBuilder

builder = SurfaceFigureBuilder()
canvas = builder.build("matplotlib")
builder.set_labels(canvas, "matplotlib", "feature", "prediction", "probability")

positions = [0.0, 1.0, 2.0]
y_grid = np.linspace(-3, 3, 100)
z = [np.exp(-0.5 * (y_grid - shift) ** 2).tolist() for shift in (-1.0, 0.0, 1.0)]

RidgelinePlot(positions, y_grid.tolist(), z, palette="viridis").render_matplotlib(canvas)
canvas.save("ridgeline.png")
```

Switch to plotly by building the canvas with `builder.build("plotly")` and
calling `render_plotly`; ridges render as `Mesh3d` fills with `Scatter3d`
outlines.
