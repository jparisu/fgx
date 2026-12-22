"""Container and query helpers for collections of validation reports."""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
from pandas import DataFrame

from fgx._validating.reporting import ClassificationReport, RegressionReport, Report


class ReportSet:
    """Collection of validation reports with filter and query helpers.

    Filtering keeps reports whose configuration matches all non-``None``
    criteria. Feature filtering is based on the ``study_feature`` names from
    each report's configured ``FeatureConfiguration`` objects.

    Querying computes one metric method (for example ``"rmse"`` or
    ``"accuracy"``) per report and returns a tabular view. Optional grouping
    aggregates the metric by mean and standard deviation for one
    configuration field.
    """

    def __init__(self, reports: list[Report]) -> None:
        """Create a set from reports.

        Args:
            reports: Reports to hold, in order.
        """
        self._reports = list(reports)

    def reports(self) -> list[Report]:
        """Return the contained reports in insertion order.

        Returns:
            A new list with the reports.
        """
        return list(self._reports)

    def __iter__(self) -> Iterator[Report]:
        """Iterate over contained reports in insertion order."""
        return iter(self._reports)

    def __len__(self) -> int:
        """Return number of contained reports."""
        return len(self._reports)

    def filter(
        self,
        locality: object | None = None,
        features: list[str] | None = None,
        k: int | None = None,
        statistic: str | None = None,
    ) -> ReportSet:
        """Return reports matching the provided configuration criteria.

        Args:
            locality: Keep reports whose locality (or factory) equals this one.
            features: Keep reports that study at least these features.
            k: Keep reports with this fold count.
            statistic: Keep reports with this statistic.

        Returns:
            A new set with the matching reports; ``None`` criteria match all.
        """
        requested_features = set(features) if features is not None else None
        filtered_reports: list[Report] = []

        for report in self._reports:
            configuration = report.configuration

            if locality is not None and configuration.locality != locality:
                continue
            if k is not None and configuration.k != k:
                continue
            if statistic is not None and configuration.statistic != statistic:
                continue

            if requested_features is not None:
                report_features = {
                    feature_configuration.study_feature
                    for feature_configuration in configuration.feature_configurations
                }
                if not requested_features.issubset(report_features):
                    continue

            filtered_reports.append(report)

        return ReportSet(filtered_reports)

    def query(self, metric: str, groupby: str | None = None) -> DataFrame:
        """Compute one metric across reports and return a tabular summary.

        Args:
            metric: Report method name, for example ``"rmse"`` or
                ``"accuracy"``.
            groupby: Optional configuration field (``"locality"``,
                ``"features"``, ``"k"`` or ``"statistic"``) to aggregate by
                mean and standard deviation.

        Returns:
            One row per report, or one row per group with ``<metric>_mean``
            and ``<metric>_std`` columns.

        Raises:
            ValueError: If the metric or the grouping field is unknown, or the
                metric does not apply to a report type.
        """
        normalized_groupby = "features" if groupby == "features_to_study" else groupby

        if len(self._reports) == 0:
            if normalized_groupby is None:
                return pd.DataFrame(columns=[metric])
            return pd.DataFrame(columns=[normalized_groupby, f"{metric}_mean", f"{metric}_std"])

        rows: list[dict[str, object]] = []
        metric_is_known = _is_known_metric(metric)
        for report in self._reports:
            metric_method = getattr(report, metric, None)
            if metric_method is None:
                if metric_is_known:
                    raise ValueError(
                        f"Metric '{metric}' is not compatible with {type(report).__name__}"
                    )
                raise ValueError(f"Unknown metric '{metric}'")
            if not callable(metric_method):
                raise ValueError(f"Unknown metric '{metric}'")

            configuration = report.configuration
            feature_names = [
                feature_configuration.study_feature
                for feature_configuration in configuration.feature_configurations
            ]
            rows.append(
                {
                    "locality": configuration.locality,
                    "features": tuple(feature_names),
                    "k": configuration.k,
                    "statistic": configuration.statistic,
                    metric: float(metric_method()),
                }
            )

        frame = pd.DataFrame(rows)
        if normalized_groupby is None:
            return frame

        if normalized_groupby not in frame.columns:
            raise ValueError(f"Unknown groupby field '{groupby}'")

        grouped = (
            frame.groupby(normalized_groupby, dropna=False, sort=False)[metric]
            .agg(["mean", "std"])
            .reset_index()
            .rename(columns={"mean": f"{metric}_mean", "std": f"{metric}_std"})
        )
        grouped[f"{metric}_std"] = grouped[f"{metric}_std"].fillna(0.0)
        return grouped

    @classmethod
    def from_runner_output(cls, reports: list[Report]) -> ReportSet:
        """Create a report set from raw runner output reports.

        Args:
            reports: Reports returned by :meth:`ValidationRunner.run`.

        Returns:
            The report set.
        """
        return cls(reports)


def _is_known_metric(metric: str) -> bool:
    """Return whether metric exists on any current report subtype."""
    metric_classes = (ClassificationReport, RegressionReport)
    return any(callable(getattr(report_class, metric, None)) for report_class in metric_classes)
