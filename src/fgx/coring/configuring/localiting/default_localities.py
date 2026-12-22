"""The three default localities of an explanation: PDP, m-PDP and l-PDP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from numpy import ndarray
from pandas import DataFrame

from fgx.coring.configuring.featuring import FeatureConfiguration
from fgx.coring.configuring.localiting.LocalityConfiguration import (
    KernelFactory,
    LocalityConfiguration,
)
from fgx.mathing.localiting.kerneling import NormalizedGaussianKernel


def default_localities(
    data: DataFrame | ndarray,
    features: Sequence[FeatureConfiguration],
    *,
    kernel: KernelFactory = NormalizedGaussianKernel,
    bandwidth_factor: float = 1.0,
    periods: Mapping[str, float] | None = None,
    smoothing: float | Mapping[str, float] | None = None,
) -> dict[str, LocalityConfiguration]:
    """Return the default localities of an explanation of ``features``.

    These are the localities an
    :class:`~fgx.coring.configuring.ExplanationConfiguration` gets when it is
    given none:

    - ``"uniform"``: :meth:`LocalityConfiguration.from_uniform`, the PDP
      (paper Eq. (2));
    - ``"marginal"``: :meth:`LocalityConfiguration.from_marginal`, the m-PDP;
    - ``"kernel"``: :meth:`LocalityConfiguration.from_kernel`, the l-PDP
      (paper Eq. (7)), with ``kernel``, ``bandwidth_factor``, ``periods`` and
      ``smoothing``.

    The result is a plain dictionary: add, replace or remove entries before
    giving it to the configuration.

    Args:
        data: Reference dataset holding every feature column.
        features: Studied feature configurations, in order.
        kernel: Kernel class of the numerical features of ``"kernel"`` (see
            :meth:`LocalityConfiguration.from_kernel`).
        bandwidth_factor: Factor applied to the Silverman widths of
            ``"kernel"``.
        periods: Period of each cyclic numerical feature.
        smoothing: Aitchison-Aitken ``lambda`` of the categorical features.

    Returns:
        ``{"uniform": ..., "marginal": ..., "kernel": ...}``.

    Raises:
        TypeError: If an option has the wrong type (see
            :meth:`LocalityConfiguration.from_kernel`).
        ValueError: If an option is out of range, or a studied column is
            missing or has missing or infinite values.
    """
    return {
        "uniform": LocalityConfiguration.from_uniform(features),
        "marginal": LocalityConfiguration.from_marginal(data, features),
        "kernel": LocalityConfiguration.from_kernel(
            data,
            features,
            kernel=kernel,
            bandwidth_factor=bandwidth_factor,
            periods=periods,
            smoothing=smoothing,
        ),
    }
