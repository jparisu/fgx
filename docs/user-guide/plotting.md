# Plotting

[`ExplanationGridPlot`][fgx.explaining.ExplanationGridPlot.ExplanationGridPlot]
draws a grid of cells, one per technique and feature,
with a shorter distribution row at the bottom.
Nothing is computed until the figure is first needed:
`save`, `to_bytes`, `show`, `figure` or `render`.

## Rows and columns

A grid has three dimensions: techniques, features and datasets.
`rows` and `cols` each take one of `"technique"`, `"feature"` and `"dataset"`;
the third dimension must have a single value.
The default is techniques in rows and features in columns.

Swap them with `rows="feature", cols="technique"`.
To compare datasets, pass a mapping of label to context and put the datasets in the columns.
This example draws the four synthetic datasets of the paper:

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import SCENARIOS, toy_regression_model
from fgx.explaining import ExplanationGridPlot

contexts = {}
for scenario in SCENARIOS:  # uniform, non_uniform_x2, non_uniform_x1, correlation
    data = SyntheticRegressionDatasetAsset(scenario, rng=0).feature_dataframe()
    base = RegressionBaseConfiguration(toy_regression_model, data)
    contexts[scenario] = ExplanationContext(ConfigurationContext(base))

plot = ExplanationGridPlot(
    contexts,
    "x1",
    techniques=["raw", "PDP", "l-PDP-std"],
    cols="dataset",
    column_titles=["Uniform", "Non-uniform $x_2$", "Non-uniform $x_1$", "Correlation"],
    panel_labels=True,
    axis_labels={"x1": "$x_1$"},
    distribution_reliability=True,
    distribution_shared_y=True,
)
plot.save("synthetic.png")
```

![Raw predictions, PDP and l-PDP with bands for the four synthetic datasets of the paper](../images/plotting_synthetic.png)

PDP draws almost the same curve for the four datasets: it ignores how \(x_1\) and \(x_2\) are distributed.
l-PDP narrows its band where \(x_2\) is concentrated, thins its line where \(x_1\) is rare,
and follows the trend of the correlated data.

## The distribution row

The bottom row shows the data of each feature: a histogram and a rug of the individual values.
For a categorical feature, one bar per category.

| Option | Effect |
|--------|--------|
| `distribution=False` | Remove the row. |
| `distribution_pdf=True` | Draw the kernel density estimate of the feature, with the l-PDP kernel. The bars become densities. |
| `distribution_reliability=True` | Draw the normalization factor \(\mathcal{K}_{\mathbf{x}_S}\) in the units of the bars. |
| `distribution_shared_y=True` | One y range for every column. Use it when the columns show the same feature. |
| `feature_bins={"temp": 20}` | Number of bins, or bin edges, per feature. The default bins follow Silverman's width. |
| `rug_size`, `top_space_factor` | Rug marker size and the space above the tallest bar. |

## Labels and titles

| Option | Effect |
|--------|--------|
| `axis_labels={"x1": "$x_1$", "l-PDP-std": "l-PDP ± std"}` | Text in place of a feature, technique or dataset name. Matplotlib mathtext and `\texttt{...}`-style commands work. |
| `feature_ticks={"mnth": {1: "Jan", 7: "Jul"}}` | Custom x ticks for a feature. |
| `panel_labels=True` | Replace the row labels by a), b), c), ... as in the paper. A list of strings sets them one by one. |
| `column_titles=[...]` | One title over each column. |
| `legend_cell=(1, 0)` | Cell of the single legend that lists every labelled series (for example the classes). The default, `"auto"`, uses the top-right cell; `None` keeps one legend per cell. |
| `axis_font_size`, `legend_font_size`, `title_font_size` | Font sizes in points. |
| `width`, `height` | Figure size in inches. |
| `shared_y=False` | Give each cell its own y range. Rows share it by default. |

## Backends

The default backend is matplotlib.
`backend="plotly"` draws the same grid as an interactive plotly figure.
It needs the `plotly` extra ([Installation](../installation.md)).

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot

data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
context = ExplanationContext(
    ConfigurationContext(RegressionBaseConfiguration(toy_regression_model, data))
)
plot = ExplanationGridPlot(context, ["x1", "x2"], backend="plotly")
plot.save("interactive.html")
```

Every option works on both backends.

## Export

`save(path)` picks the format from the file suffix:
`.png`, `.svg`, `.pdf` and the other formats of the backend,
plus `.html` and `.json` with plotly.
Plotly image formats need kaleido (part of the `plotly` extra).

`to_bytes(format)` returns the encoded figure without writing a file,
for a web server, a database or a notebook.
Extra keyword arguments go to the backend:
`dpi` for matplotlib, `include_plotlyjs` or `scale` for plotly.

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot

data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
context = ExplanationContext(
    ConfigurationContext(RegressionBaseConfiguration(toy_regression_model, data))
)
plot = ExplanationGridPlot(context, "x1")

png = plot.to_bytes("png", dpi=200)
svg = plot.to_bytes("svg")
print(png[:4])  # b'\x89PNG'
```

`figure` returns the backend figure (a matplotlib `Figure` or a plotly `Figure`) for changes fgx does not cover:

```python
from fgx.coring import ExplanationContext
from fgx.coring.configuring import ConfigurationContext
from fgx.coring.configuring.basing import RegressionBaseConfiguration
from fgx.datasetting import SyntheticRegressionDatasetAsset
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining import ExplanationGridPlot

data = SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
context = ExplanationContext(
    ConfigurationContext(RegressionBaseConfiguration(toy_regression_model, data))
)
plot = ExplanationGridPlot(context, "x1")

figure = plot.figure
figure.suptitle("g(x1, x2) = sin(x1) + x2 on correlated data")
figure.savefig("titled.png", dpi=150)
```

`show()` opens the figure in a window, or displays it inline in a notebook.

## Your own figures

`fgx.visualizing` holds the backend-independent drawing layer that the grid is built on.
Every element renders on a matplotlib axes or a plotly figure through a canvas:

```python
import matplotlib.pyplot as plt

from fgx.visualizing import Color, Line, LineParameter, MatplotlibCanvas, Scatter

fig, ax = plt.subplots()
canvas = MatplotlibCanvas(ax)
Line(
    x=[0, 1, 2, 3],
    y=[0, 1, 0, 1],
    params=LineParameter(color=Color.from_name("teal"), linewidth=2.0, linestyle="--"),
).render_matplotlib(canvas)
Scatter([0, 1, 2, 3], [0, 1, 0, 1]).render_matplotlib(canvas)
canvas.save("elements.png")
```

The same element renders on plotly with `PlotlyCanvas(plotly.graph_objects.Figure())`
and `render_plotly(canvas)`.
The elements (points, lines, areas, histograms, box and violin plots) and the composite plotters
are listed in the [`fgx.visualizing` reference](../api/visualizing.md).
To compute the numbers behind a cell, use `ExplanationSummary`
([Techniques](techniques.md#numbers-instead-of-plots)).
