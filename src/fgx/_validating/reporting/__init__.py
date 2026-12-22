"""Report classes for validation outcomes."""

from fgx._validating.reporting.ClassificationReport import ClassificationReport
from fgx._validating.reporting.RegressionReport import RegressionReport
from fgx._validating.reporting.Report import Report

__all__ = ["Report", "ClassificationReport", "RegressionReport"]
