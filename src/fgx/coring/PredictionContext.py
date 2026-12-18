"""Prediction context for caching grid-aligned model predictions."""

from __future__ import annotations

from fgx.coring.configuring import ConfigurationContext
from fgx.mathing.dataholding import HyperPlane


class PredictionContext:
    """Wrap a configuration context and cache its grid predictions.

    The context delegates actual prediction generation to
    :class:`ConfigurationContext`, then memoizes the resulting
    :class:`HyperPlane` so repeated access does not call the model again.
    """

    def __init__(self, configuration_context: ConfigurationContext) -> None:
        """Initialize the prediction context.

        Args:
            configuration_context: Configuration context providing the virtual
                dataset and grid-aligned predictions.
        """
        self.configuration_context = configuration_context
        self._predictions_cache: HyperPlane | None = None

    def predictions(self) -> HyperPlane:
        """Return cached grid predictions for the configuration context.

        Returns:
            The hyperplane of :meth:`ConfigurationContext.get_grid_predictions`,
            computed on the first call only.
        """
        if self._predictions_cache is None:
            self._predictions_cache = self.configuration_context.get_grid_predictions()
        return self._predictions_cache
