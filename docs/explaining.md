# Explaining

The `fgx.explaining` module turns explanations into figures. It is the one place
where the domain side (`fgx.coring` explanations) meets the domain-agnostic
`fgx.visualizing` layers, so `fgx.visualizing` never depends on explanations.

The main entry point is `ExplanationGridPlot`: a grid of subplots where each cell
plots one explanation technique of one study feature, with the study feature on
the x axis and the model response on the y axis (a line for regression, a
probability in `[0, 1]` for classification).

## Quick start

```python
from fgx.explaining import ExplanationGridPlot

# `context` is an fgx.coring.ExplanationContext.
ExplanationGridPlot(context, features="x1").show()
```

That one-liner renders the default techniques (`PDP`, `l-PDP`, `m-PDP`) as rows,
the feature `x1` as the single column, and a shorter distribution box under the
column showing the feature histogram and a rug.

## Techniques by name

Techniques are referenced by friendly names resolved through an extensible
registry:

| Name    | Locality   | Default rendering                                   |
| --------------- | ---------- | ------------------------------------------------------------- |
| `PDP`           | `uniform`  | full ICE lines (light blue) + PDP mean (navy)                 |
| `m-PDP`         | `marginal` | per-bin m-ICE segments (light brown) + m-PDP mean (brown)     |
| `l-PDP`         | `kernel`   | kernel-weighted l-ICE lines (green) + l-PDP mean, width ∝ reliability |
| `l-PDP-std`     | `kernel`   | two-level weighted-std band (green) + l-PDP mean              |
| `all`           | –          | PDP / m-PDP / l-PDP mean curves overlaid                      |
| `PDP-class`     | `uniform`  | stacked per-class probability areas                           |
| `l-PDP-class`   | `kernel`   | stacked per-class probability areas, scaled by reliability    |
| `class-violin`  | –          | per category of a categorical feature, one violin per class of its predicted probability |
| `class-box`     | –          | same as `class-violin` but as box plots                       |
| `raw`           | –          | scatter of the base dataset points (colored by class if classification) |

Every expectation technique accepts params such as `show_ice`, `show_band`,
`ice_color`, `line_color`, `linewidth`, and `reliability_width`.

Pass a list of names, or `(name, params)` pairs to override a technique's style:

```python
ExplanationGridPlot(
    context,
    features="x1",
    techniques=["raw", "PDP", ("l-PDP", {"ice_color": "steelblue"})],
).save("explanation.png")
```

## Grids and dimension binding

Rows and columns each bind to one varying dimension — `technique`, `feature`, or
`dataset`. The third dimension must be single-valued. The default is
`rows="technique"`, `cols="feature"`.

```python
# Features as columns, techniques as rows (the reference layout):
ExplanationGridPlot(context, features=["x1", "x2"], techniques=["PDP", "l-PDP"])

# Swap them: features as rows, techniques as columns:
ExplanationGridPlot(
    context, features=["x1", "x2"], techniques=["PDP", "l-PDP"],
    rows="feature", cols="technique",
)
```

## Classification

For classification models, choose the class to plot (the first class by
default); the y axis is the class probability:

```python
ExplanationGridPlot(context, features="x1", class_selector="class_1").show()
```

### Categorical features (box / violin / stacked histogram)

Mark a categorical feature with `categorical_features` (encode string categories
as integer codes so the locality layer can consume a numeric dataset). Two ways
to plot it:

**Dedicated techniques** — `class-violin` (default) and `class-box` show, per
category, one distribution per class of that class's predicted probability:

```python
ExplanationGridPlot(
    context,
    features="island",
    techniques=["class-violin"],      # or "class-box"
    categorical_features=["island"],
).show()
```

**Inside a mixed grid** — the standard classification rows adapt to the feature
kind automatically, so one grid can mix numerical and categorical columns. For a
categorical column, `class-dist` becomes a stacked histogram of the class
composition, `PDP-class` a box, and `l-PDP-class` a violin (numerical columns
keep the continuous curves):

```python
ExplanationGridPlot(
    context,
    features=["bill_length_mm", "flipper_length_mm", "island"],
    techniques=["class-dist", "PDP-class", "l-PDP-class"],
    categorical_features=["island"],
).show()
```

## Backends

Everything works identically on both backends via the `backend` argument:

```python
ExplanationGridPlot(context, features="x1", backend="plotly").save("out.png")
```

## Under the hood (reuse)

`ExplanationGridPlot` is thin glue over three reusable layers:

- `fgx.coring.summarizing.ExplanationSummary` — locality-weighted aggregation of
  an `FGXplanation` into a PDP curve, ICE bundle, and uncertainty band.
- `fgx.visualizing.plotting` — generic converters from math data to composite
  plots (`LinePlot`, `BandPlot`, `WeightedLinePlot`, `DistributionPlot`, …).
- `fgx.visualizing.composing` — the backend-agnostic grid of cell canvases.

You can use those layers directly for custom figures without going through
`fgx.explaining`.

## 3D distribution surface

`FeatureDistributionSurfacePlot` is a standalone facade for a **3D** study of one
feature. Instead of a mean line in 2D, it shows how the whole prediction
*distribution* evolves along the feature: x is the study-feature value, y the
prediction, and z (vertical) the probability.

For each feature value it evaluates the locality-weighted, Silverman-kernel KDE
of the prediction distribution and draws it as a filled area, so the areas form a
palette-colored ridgeline. On the ground plane it overlays the raw
`(feature, prediction)` scatter and the locality mean as a dashed line.

```python
from fgx.explaining import FeatureDistributionSurfacePlot

# `context` is an fgx.coring.ExplanationContext.
FeatureDistributionSurfacePlot(context, "x1", technique="l-PDP").show()
```

The `technique` chooses the locality behind the ridge distributions and the
dashed ground line, and titles the scene: `"PDP"` (uniform), `"l-PDP"` (kernel,
the default), or `"m-PDP"` (marginal). Both backends are supported:

```python
FeatureDistributionSurfacePlot(
    context, "x1", technique="m-PDP", backend="plotly"
).save("surface.png")
```

Each studied-feature value becomes one parallel PDF area. A dense feature grid is
subsampled to `n_ridges` (default 15) evenly spaced values so the areas stay
distinct instead of merging into a solid surface; peaks are true (un-normalized)
densities so their heights are comparable across areas.

Style overrides (palette, area opacity, scatter/line colors, KDE resolution,
`n_ridges`) go through `params`, forwarded to
`FeatureDistributionSurface.default_params`:

```python
FeatureDistributionSurfacePlot(
    context, "x1", params={"palette": "plasma", "area_alpha": 0.5, "n_ridges": 12}
).show()
```

Like `ExplanationGridPlot`, all drawing goes through `fgx.visualizing` — here the
`fgx.visualizing.surfacing` 3D layer — and all data through `FGXplanation` and
`ExplanationSummary`.
