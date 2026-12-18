# fgx.validating

Measures how well a locality predicts the model on held-out rows.
For every held-out point, the runner compares the model prediction with the
locality-weighted mean (or median, or mode) of the ICE predictions of the
training fold, next to two baselines.

```python
from fgx.validating import (
    ReportSet,
    ValidationConfiguration,
    ValidationRunner,
    ValidationSuite,
)
```

## Configuration and runner

::: fgx.validating.ValidationConfiguration.ValidationConfiguration

::: fgx.validating.ValidationSuite.ValidationSuite

::: fgx.validating.ValidationRunner.ValidationRunner

## Reports

::: fgx.validating.reporting.Report.Report

::: fgx.validating.reporting.RegressionReport.RegressionReport

::: fgx.validating.reporting.ClassificationReport.ClassificationReport

::: fgx.validating.resulting.ReportSet.ReportSet
