# fgx.explaining._surfacing

!!! warning "Work in progress"
    These packages are private and a work in progress: their names start with `_`,
    and their API may change or go away without notice.

Draws the whole distribution of the predictions at each value of one feature,
as a 3D ridgeline: the feature on x, the prediction on y and the probability on z.
`fgx.explaining._surfacing` computes and draws the study;
`fgx.visualizing._surfacing` holds its 3D elements.

```python
import fgx
from fgx.datasetting.synthetic_scenarios import toy_regression_model
from fgx.explaining._surfacing import FeatureDistributionSurfacePlot

data = fgx.SyntheticRegressionDatasetAsset("correlation", n=300, rng=0).feature_dataframe()
base = fgx.RegressionBaseConfiguration(toy_regression_model, data)
plot = FeatureDistributionSurfacePlot.from_default(base, "x1", technique="l-PDP")
plot.save("surface.png")
```

## Distribution surface

::: fgx.explaining._surfacing.FeatureDistributionSurfacePlot.FeatureDistributionSurfacePlot

::: fgx.explaining._surfacing.FeatureDistributionSurface.FeatureDistributionSurface

## 3D elements: fgx.visualizing._surfacing

::: fgx.visualizing._surfacing.SurfaceFigureBuilder.SurfaceFigureBuilder

::: fgx.visualizing._surfacing.RidgelinePlot.RidgelinePlot

::: fgx.visualizing._surfacing.RidgeArea.RidgeArea

::: fgx.visualizing._surfacing.WallArea.WallArea

::: fgx.visualizing._surfacing.Line3D.Line3D

::: fgx.visualizing._surfacing.Scatter3D.Scatter3D
