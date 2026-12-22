# Plotting

[`ExplanationGridPlot`][fgx.explaining.gridding.ExplanationGridPlot.ExplanationGridPlot]
draws a grid of cells, one per row of techniques and feature,
with a shorter distribution row at the bottom.
The cells of a column share the x axis and the cells of a row share the y axis.
Nothing is computed until the figure is first needed:
`save`, `to_bytes`, `show`, `figure` or `render`.

Every cell explains one feature, so the plot takes one
[`ExplanationContext`][fgx.coring.ExplanationContext.ExplanationContext] per feature,
each studying only that feature:

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)

contexts = []
for name in ("x1", "x2"):
    feature = fgx.NumericalFeatureConfiguration.from_default(data, name)
    contexts.append(fgx.ExplanationContext(fgx.ExplanationConfiguration(base, [feature])))

fgx.ExplanationGridPlot(contexts, techniques=["PDP", "l-PDP"]).save("contexts.png")
```

The contexts keep what they computed, so a context explained before is not computed again.
[`ExplanationGridPlot.from_default`][fgx.explaining.gridding.ExplanationGridPlot.ExplanationGridPlot.from_default]
builds the contexts for you from the model and data and the feature names,
with the defaults and the options of the next sections;
the other arguments are the same as the constructor's.
The examples of this guide use it.

## Rows and columns

A grid has three dimensions: techniques, features and datasets.
A technique here is a row of `techniques`: the names drawn together in one cell
([Techniques](techniques.md#rows-of-techniques)).
`rows` and `cols` each take one of `"technique"`, `"feature"` and `"dataset"`;
the third dimension must have a single value.
The default is techniques in rows and features in columns.

Swap them with `rows="feature", cols="technique"`.
To compare datasets, pass a mapping of label to model and data
(or, to the constructor, of label to contexts) and put the datasets in the columns.
This example draws the four synthetic datasets of the paper:

```python
import fgx
from fgx.datasetting.synthetic_scenarios import SCENARIOS, toy_regression_model

bases = {}
for scenario in SCENARIOS:  # uniform, non_uniform_x2, non_uniform_x1, correlation
    data = fgx.SyntheticRegressionDatasetAsset(scenario, rng=0).feature_dataframe()
    bases[scenario] = fgx.RegressionBaseConfiguration(toy_regression_model, data)

plot = fgx.ExplanationGridPlot.from_default(
    bases,
    "x1",
    techniques=["raw", ["ICE", "PDP"], ["l-PDP-std", "l-PDP"]],
    cols="dataset",
    column_titles=["Uniform", "Non-uniform $x_2$", "Non-uniform $x_1$", "Correlation"],
    panel_labels=True,
    axis_labels={"x1": "$x_1$"},
    distribution_reliability=True,
    distribution_relative=False,  # the same feature in every column: compare absolute counts
)
plot.save("synthetic.png")
```

![Raw predictions, PDP and l-PDP with bands for the four synthetic datasets of the paper](../images/plotting_synthetic.png)

PDP draws almost the same curve for the four datasets: it ignores how \(x_1\) and \(x_2\) are distributed.
l-PDP narrows its band where \(x_2\) is concentrated, thins its line where \(x_1\) is rare,
and follows the trend of the correlated data.

## What each cell explains

These options of `from_default` change the explanations rather than their look
(with the constructor, the contexts fix them).
Each one is described on its own page.

| Option | Effect | Page |
|--------|--------|------|
| `techniques`, `band_mode` | The rows of the grid, and `"std"` or `"minmax"` bands. | [Techniques](techniques.md) |
| `grid_size`, `categorical_features`, `cyclic_features`, `categorical_smoothing` | The values explained and the kind of each feature. | [Feature types](feature-types.md) |
| `kernel`, `bandwidth_factor`, `localities` | The weights of l-PDP and m-PDP. | [Kernels](kernels.md) |
| `class_selector` | The class drawn by the line techniques of a classifier. | [Classification](classification.md) |

## The distribution row

The bottom row shows the data of each feature: a histogram and a rug of the individual values.
For a categorical feature, one bar per category.

| Option | Effect |
|--------|--------|
| `distribution=False` | Remove the row. |
| `distribution_pdf=True` | Draw the kernel density estimate of the feature, with the l-PDP kernel. The bars become densities. |
| `distribution_reliability=True` | Draw the normalization factor \(\mathcal{K}_{\mathbf{x}_S}\) of l-PDP over the bars of a numerical feature. |
| `reliability_units` | Units of that line. `"count"`: \(\mathcal{K}_{\mathbf{x}_S}\) itself, in the units of the bars (the expected count of a bin, or a density with `distribution_pdf=True`). `"relative"`: \(\mathcal{K}_{\mathbf{x}_S} / \max \mathcal{K}\), with its peak at the tallest bar. `"auto"` (default): `"count"` when the l-PDP locality is a kernel, `"relative"` otherwise. `"count"` with a locality that is not a kernel raises `ValueError`. |
| `distribution_relative=False` | Draw absolute counts or densities. By default each column's bars and lines are divided by the tallest one, so every column spans 0 to 1 and different features compare on the shared axis. Use `False` when every column shows the same feature. |
| `distribution_fade_outside=False` | Draw every bar alike. By default the parts of the bars outside the feature values (where no curve is computed) are faded, with a dashed border. |
| `distribution_shared_y=False` | Give each column its own y range. By default every column shares the y range of the tallest bar. |
| `feature_bins={"temp": 20}` | Number of bins, or bin edges, per feature. The default bins follow Silverman's width, or centre one bin on each integer of an integer feature with at most 25 values. |
| `rug_size`, `top_space_factor` | Rug marker size and the space above the tallest bar. |

With a kernel, \(\mathcal{K}_{\mathbf{x}_S} \approx N\, p(\mathbf{x}_S)\),
so in `"count"` units the line is a smoothed version of the bars.
[Techniques](techniques.md#reliability-and-the-normalization-factor) explains the normalization factor.

## Labels, titles and legend

| Option | Effect |
|--------|--------|
| `axis_labels={"x1": "$x_1$", "l-PDP-std + l-PDP": "l-PDP ± std"}` | Text in place of a feature or dataset name, or of the label of a row of techniques (its names joined with ` + `). Matplotlib mathtext and `\texttt{...}`-style commands work. |
| `feature_ticks={"mnth": {1: "Jan", 7: "Jul"}}` | Custom x ticks for a feature. |
| `panel_labels=True` | Replace the row labels by a), b), c), ... as in the paper. A list of strings sets them one by one. |
| `column_titles=[...]` | One title over each column. |
| `legend_cell` | Where the legend goes. The default, `"auto"`, draws one legend in the top-right cell that lists every labelled series once, such as the classes. A `(row, column)` pair picks another cell (negative indices count from the end); `None` keeps one legend per cell. |
| `axis_font_size`, `legend_font_size`, `title_font_size` | Font sizes in points. |
| `width`, `height` | Figure size in inches. |
| `shared_y=False` | Give each cell its own y range. Rows share it by default; `"all"` gives every main cell one range. |
| `feature_limits={"x1": (-3.3, 3.3)}` | The x range of every cell of a feature's column. |
| `show_ticks=False` | Remove the tick marks and numbers of every cell. |
| `panel_label_font_size` | Size of the `panel_labels` letters, when it should differ from `title_font_size`. |

For a classifier, a row that draws one class names it, as in `ICE + PDP: P(yes)`; an `axis_labels` entry for that row replaces the whole text.

## Backends

The default backend is matplotlib.
The backend is chosen when the figure is drawn:
`backend="plotly"` in `save`, `to_bytes`, `figure`, `show` or `render`
draws the same grid as an interactive plotly figure.
It needs the `plotly` extra ([Installation](../installation.md)).

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)

plot = fgx.ExplanationGridPlot.from_default(base, ["x1", "x2"])
plot.save("interactive.html", backend="plotly")
```

Every option works on both backends.
The grid keeps the figure it drew, so later calls reuse it unless they ask for the other backend.

## Export

`save(path)` picks the format from the file suffix:
`.png`, `.svg`, `.pdf` and the other formats of the backend,
plus `.html` and `.json` with plotly.
Plotly image formats need kaleido (part of the `plotly` extra).

`to_bytes(format)` returns the encoded figure without writing a file,
for a web server, a database or a notebook.
Extra keyword arguments of both go to the backend:
`dpi` for matplotlib (`save("figure.png", dpi=300)`), `include_plotlyjs` or `scale` for plotly.

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
plot = fgx.ExplanationGridPlot.from_default(base, "x1")

png = plot.to_bytes("png", dpi=200)
svg = plot.to_bytes("svg")
print(png[:4])  # b'\x89PNG'
```

`figure()` returns the backend figure (a matplotlib `Figure` or a plotly `Figure`) for changes fgx does not cover:

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
plot = fgx.ExplanationGridPlot.from_default(base, "x1")

figure = plot.figure()
figure.suptitle("g(x1, x2) = sin(x1) + x2 on correlated data")
figure.savefig("titled.png", dpi=150)
```

`show()` displays the figure (a window from a script, inline in a notebook).

Every matplotlib figure stays in memory until it is closed.
When you save many figures in a loop, call `close()` after `save`:

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)

for feature in ["x1", "x2"]:
    plot = fgx.ExplanationGridPlot.from_default(base, feature)
    plot.save(f"{feature}.png")
    plot.close()
```

## One canvas

A [`Canvas`][fgx.explaining.canvasing.Canvas.Canvas] is one cell on its own:
the techniques of one feature, drawn on one figure.
A name is enough:

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)

fgx.Canvas.from_default(base, "x1", "l-PDP").save("lpdp.png")

canvas = fgx.Canvas.from_default(base, "x1", ["l-PDP-std", "l-PDP"], grid_size=50)
figure = canvas.figure()  # a matplotlib Figure; figure(backend="plotly") for plotly
figure.savefig("lpdp_band.png")
```

A canvas takes the techniques of one row of the grid, drawn in order.
`Canvas.from_default` takes the options of the grid's `from_default`, with the same names and types:
`categorical_features`, `cyclic_features`, `categorical_smoothing`, `grid_size`, `kernel`,
`bandwidth_factor` and `localities`, plus the constructor's `class_selector`, `registry` and `band_mode`.
So one dictionary of options serves both.
`Canvas(context, techniques)` takes an `ExplanationContext` that studies one feature.
`save`, `to_bytes`, `show` and `figure` draw it on a new figure,
with `backend`, `width` and `height` arguments;
`figure` returns the matplotlib or plotly figure.

### In your own figure

`draw` draws the canvas on a figure you made, and the target decides the backend.
Give it matplotlib axes:

```python
import matplotlib.pyplot as plt

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
fgx.Canvas.from_default(base, "x1", ["l-ICE", "l-PDP"]).draw(left)
fgx.Canvas.from_default(base, "x2", ["l-ICE", "l-PDP"]).draw(right)
left.set_xlabel("$x_1$")
right.set_xlabel("$x_2$")
fig.savefig("two_features.png")
```

or a plotly figure and the row and column of a `make_subplots` cell (both start at 1):

```python
from plotly.subplots import make_subplots

fig = make_subplots(rows=1, cols=2, shared_yaxes=True)
fgx.Canvas.from_default(base, "x1", ["ICE", "PDP"]).draw(fig, row=1, col=1)
fgx.Canvas.from_default(base, "x1", ["l-ICE", "l-PDP"]).draw(fig, row=1, col=2)
fig.write_html("pdp_and_lpdp.html")
```

The plotly figure needs the `plotly` extra.

### The canvases of a grid

`canvas(row, col)` returns the canvas of a cell of a grid, counted from 0.
Its context gives the explanation behind it:
`context().generate(locality)` returns the
[`FGXplanation`][fgx.coring.FGXplanation.FGXplanation] of a locality,
for numbers or drawings fgx does not make.

```python
plot = fgx.ExplanationGridPlot.from_default(base, ["x1", "x2"])
cell = plot.canvas(1, 0)  # the second row (l-ICE + l-PDP), the first column (x1)
print(cell.feature(), cell.label())  # x1 l-ICE + l-PDP

explanation = cell.context().generate("kernel")
summary = fgx.ExplanationSummary1D(explanation)
print(summary.pdp_curve().y.shape)  # (100,): the l-PDP at every grid value
```

The canvas uses the grid's own context, so an explanation the grid computed is not computed again.
[Techniques](techniques.md#numbers-instead-of-plots) shows what an explanation summary computes.

## Drawing elements

`fgx.visualizing` holds the backend-independent drawing code that the grid is built on.
Every element renders on a matplotlib axes or a plotly figure through a panel:

```python
import matplotlib.pyplot as plt

from fgx.visualizing import Color, Line, LineParameter, MatplotlibPanel, Scatter

fig, ax = plt.subplots()
panel = MatplotlibPanel(ax)
Line(
    x=[0, 1, 2, 3],
    y=[0, 1, 0, 1],
    params=LineParameter(color=Color.from_name("teal"), linewidth=2.0, linestyle="--"),
).render_matplotlib(panel)
Scatter([0, 1, 2, 3], [0, 1, 0, 1]).render_matplotlib(panel)
panel.save("elements.png")
```

The same element renders on plotly with `PlotlyPanel(plotly.graph_objects.Figure())`
and `render_plotly(panel)`.
The elements (points, lines, line clouds, areas, histograms, box and violin plots)
are listed in the [`fgx.visualizing` reference](../api/visualizing.md).
To compute the numbers behind a cell, use `ExplanationSummary1D`
([Techniques](techniques.md#numbers-instead-of-plots)).
