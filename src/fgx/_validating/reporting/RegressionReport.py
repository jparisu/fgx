"""Regression-focused validation report."""

from __future__ import annotations

import numpy as np

from fgx._validating.reporting.Report import Report


class RegressionReport(Report):
    """Validation report exposing regression metrics.

    The report operates on scalar explanation/actual values and provides
    common summary metrics: MAE, RMSE, R2, and signed mean error.
    """

    def mae(self) -> float:
        """Return the mean absolute error of the explanation values.

        Returns:
            ``mean(|explanation - actual|)``, or ``0.0`` for an empty report.
        """
        errors = np.asarray(self.errors(), dtype=float)
        if errors.size == 0:
            return 0.0
        return float(np.mean(np.abs(errors)))

    def rmse(self) -> float:
        """Return the root mean squared error of the explanation values.

        Returns:
            ``sqrt(mean((explanation - actual)^2))``, or ``0.0`` for an empty report.
        """
        errors = np.asarray(self.errors(), dtype=float)
        if errors.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(errors))))

    def r2(self) -> float:
        """Return the coefficient of determination of the explanation values.

        Returns:
            ``1 - SS_res / SS_tot``, or ``0.0`` for an empty report or constant actual values.
        """
        actual = np.asarray(self.actual_values(), dtype=float)
        explained = np.asarray(self.explanation_values(), dtype=float)
        if actual.size == 0:
            return 0.0

        residual_sum = float(np.sum(np.square(explained - actual)))
        centered = actual - float(np.mean(actual))
        total_sum = float(np.sum(np.square(centered)))
        if total_sum == 0.0:
            return 0.0

        return 1.0 - (residual_sum / total_sum)

    def mean_error(self) -> float:
        """Return the signed mean error (bias) of the explanation values.

        Returns:
            ``mean(explanation - actual)``, or ``0.0`` for an empty report.
        """
        errors = np.asarray(self.errors(), dtype=float)
        if errors.size == 0:
            return 0.0
        return float(np.mean(errors))

    def mean_baseline_mae(self) -> float:
        """Return the mean absolute error of the mean-prediction baseline.

        Returns:
            The baseline MAE, or ``0.0`` for an empty report.
        """
        errors = np.asarray(self.mean_baseline_errors(), dtype=float)
        if errors.size == 0:
            return 0.0
        return float(np.mean(np.abs(errors)))

    def mean_baseline_rmse(self) -> float:
        """Return the root mean squared error of the mean-prediction baseline.

        Returns:
            The baseline RMSE, or ``0.0`` for an empty report.
        """
        errors = np.asarray(self.mean_baseline_errors(), dtype=float)
        if errors.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(errors))))

    def mean_baseline_r2(self) -> float:
        """Return the coefficient of determination of the mean-prediction baseline.

        Returns:
            The baseline R², or ``0.0`` for an empty report or constant actual values.
        """
        actual = np.asarray(self.actual_values(), dtype=float)
        baseline = np.asarray(self.mean_baseline_values(), dtype=float)
        if actual.size == 0:
            return 0.0
        residual_sum = float(np.sum(np.square(baseline - actual)))
        centered = actual - float(np.mean(actual))
        total_sum = float(np.sum(np.square(centered)))
        if total_sum == 0.0:
            return 0.0
        return 1.0 - (residual_sum / total_sum)

    def nn_baseline_mae(self, k: int = 1) -> float:
        """Return the mean absolute error of the nearest-neighbor baseline.

        Args:
            k: Number of neighbors of the baseline.

        Returns:
            The baseline MAE, or ``0.0`` for an empty report.
        """
        errors = np.asarray(self.nn_baseline_errors(k), dtype=float)
        if errors.size == 0:
            return 0.0
        return float(np.mean(np.abs(errors)))

    def nn_baseline_rmse(self, k: int = 1) -> float:
        """Return the root mean squared error of the nearest-neighbor baseline.

        Args:
            k: Number of neighbors of the baseline.

        Returns:
            The baseline RMSE, or ``0.0`` for an empty report.
        """
        errors = np.asarray(self.nn_baseline_errors(k), dtype=float)
        if errors.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(errors))))

    def nn_baseline_r2(self, k: int = 1) -> float:
        """Return the coefficient of determination of the nearest-neighbor baseline.

        Args:
            k: Number of neighbors of the baseline.

        Returns:
            The baseline R², or ``0.0`` for an empty report or constant actual values.
        """
        actual = np.asarray(self.actual_values(), dtype=float)
        baseline = np.asarray(self.nn_baseline_values(k), dtype=float)
        if actual.size == 0:
            return 0.0
        residual_sum = float(np.sum(np.square(baseline - actual)))
        centered = actual - float(np.mean(actual))
        total_sum = float(np.sum(np.square(centered)))
        if total_sum == 0.0:
            return 0.0
        return 1.0 - (residual_sum / total_sum)
