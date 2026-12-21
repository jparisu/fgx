"""Top-level context that turns a configuration into explanations."""

from __future__ import annotations

import numpy as np

from fgx.coring._shared import pairwise_weights
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.FGXplanation import FGXplanation
from fgx.mathing.dataholding import HyperPlane


class ExplanationContext:
    """Generate explanations from an explanation configuration.

    The configuration fixes everything beforehand (model, data, studied
    features and localities); the context computes from it and remembers what
    it computed: the model is called once for the predictions of the whole
    grid, and the weights of each locality are computed once. Every locality
    reuses the same predictions: ``"uniform"`` gives PDP/ICE (paper Eq. (2)),
    ``"marginal"`` m-PDP/m-ICE and ``"kernel"`` l-PDP/l-ICE (paper Eq. (7)).
    """

    def __init__(self, configuration: ExplanationConfiguration) -> None:
        """Initialize the explanation context.

        Args:
            configuration: Configuration of the explanation: model, reference
                dataset, studied feature values and localities.

        Raises:
            TypeError: If ``configuration`` is not an
                :class:`ExplanationConfiguration`.
        """
        if not isinstance(configuration, ExplanationConfiguration):
            raise TypeError(
                "configuration must be an ExplanationConfiguration, "
                f"got {type(configuration).__name__}"
            )
        self.configuration = configuration
        self._predictions: HyperPlane | None = None
        self._weights: dict[str, HyperPlane] = {}

    def predictions(self) -> HyperPlane:
        """Return the grid-aligned model predictions.

        The model runs once, on the whole virtual dataset (see
        :meth:`ExplanationConfiguration.get_grid_predictions`); later calls
        return the same hyperplane.

        Returns:
            The predictions ``f(x_S, x_C^(i))`` of every grid cell.
        """
        if self._predictions is None:
            self._predictions = self.configuration.get_grid_predictions()
        return self._predictions

    def weights(self, locality: str) -> HyperPlane:
        """Return the weight of every grid point for every instance.

        For grid point ``g`` and reference instance ``i`` the weight is
        ``locality(x_S^(i), x_S^g)`` on the studied features: the kernel
        ``K_HS(x_S, x_S^(i))`` of the l-PDP estimator (paper Eq. (7)) or the
        bin indicator of the m-PDP. The weights of a locality are computed
        once. They do not call the model.

        Args:
            locality: Name of a locality of the configuration.

        Returns:
            Weights over :meth:`ExplanationConfiguration.get_grid` (the same
            grid instance as :meth:`predictions`).

        Raises:
            KeyError: If no locality has that name.
            ValueError: If a studied column has missing or infinite values.
        """
        if locality not in self._weights:
            configured = self.configuration.locality(locality).locality
            grid = self.configuration.get_grid()
            references = self.configuration.reference_points()
            dimension = references.shape[1]
            if dimension == 0:
                values = np.ones(grid.shape(), dtype=float)
            else:
                points = self.configuration.grid_points().reshape(-1, dimension)
                values = pairwise_weights(configured, points, references).reshape(grid.shape())
            self._weights[locality] = HyperPlane(grid, values)
        return self._weights[locality]

    def generate(self, locality: str) -> FGXplanation:
        """Generate an explanation using a named locality.

        The predictions ``f(x_S, x_C^(i))`` of every grid point and instance
        are paired with the weights ``locality(x_S^(i), x_S)`` of
        :meth:`weights`; both share the same grid, whose last axis is the
        reference-row (dataset-index) axis.

        Args:
            locality: Name of a locality of the configuration (``"uniform"``,
                ``"marginal"``, ``"kernel"`` or a custom one).

        Returns:
            The explanation bundling predictions and weights.

        Raises:
            KeyError: If no locality has that name.
        """
        weights = self.weights(locality)
        return FGXplanation(predictions=self.predictions(), weights=weights)
