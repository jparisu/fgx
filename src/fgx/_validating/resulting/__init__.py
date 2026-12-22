"""Result aggregation API for collections of validation reports.

The submodule exposes :class:`ReportSet`, a lightweight container used to
filter reports by validation-configuration criteria and to query one metric
across reports with optional grouped summary statistics.
"""

from fgx._validating.resulting.ReportSet import ReportSet

__all__ = ["ReportSet"]
