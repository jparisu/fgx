"""Base class for analytic parametric distributions."""

from __future__ import annotations

from abc import ABC

from fgx.mathing.distributing.Distribution import Distribution


class ParametricDistribution(Distribution, ABC):
    """Provide shared confidence-interval behavior for parametric distributions."""

    def _resolve_sample_size(self, sample_size: int | None) -> float:
        """Require an explicit positive sample size for confidence intervals."""
        if sample_size is None or sample_size <= 0:
            raise ValueError("Parametric distributions require a strictly positive sample_size.")
        return float(sample_size)
