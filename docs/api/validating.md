# fgx._validating

!!! warning "Work in progress"
    This package is private and a work in progress: its name starts with `_`,
    and its API may change or go away without notice.

Measures how well a locality predicts the model on held-out rows.
For every held-out point, the runner compares the model prediction with the
locality-weighted mean (or median, or mode) of the ICE predictions of the
training fold, next to two baselines.

```python
from fgx._validating import (
    ReportSet,
    ValidationConfiguration,
    ValidationRunner,
    ValidationSuite,
)
```

## Configuration and runner

::: fgx._validating.ValidationConfiguration.ValidationConfiguration

::: fgx._validating.ValidationSuite.ValidationSuite

::: fgx._validating.ValidationRunner.ValidationRunner

## Reports

::: fgx._validating.reporting.Report.Report

::: fgx._validating.reporting.RegressionReport.RegressionReport

::: fgx._validating.reporting.ClassificationReport.ClassificationReport

::: fgx._validating.resulting.ReportSet.ReportSet
