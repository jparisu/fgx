"""Top-level context for generating explanation objects."""

from __future__ import annotations

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.LocalityContext import LocalityContext
from fgx.coring.PredictionContext import PredictionContext


class ExplanationContext:
    """Compose configuration, locality, and prediction contexts.

    The context wires together the virtual dataset expansion, grid-aligned
    predictions, and named locality weighting strategies to produce
    :class:`FGXplanation` objects. The model is called once (predictions are
    cached), and every locality reuses those predictions: ``"uniform"`` gives
    PDP/ICE (paper Eq. (2)), ``"marginal"`` m-PDP/m-ICE and ``"kernel"``
    l-PDP/l-ICE (paper Eq. (7)).
    """

    def __init__(self, configuration_context: ConfigurationContext) -> None:
        """Initialize the explanation context.

        Args:
            configuration_context: Configuration context describing the model,
                reference dataset, and studied feature values.

        Raises:
            ValueError: If a studied feature of the reference dataset has
                missing values (see :class:`LocalityContext`).
        """
        self.configuration_context = configuration_context
        self.locality_context = LocalityContext(configuration_context)
        self.prediction_context = PredictionContext(configuration_context)

    def generate(self, locality: str) -> FGXplanation:
        """Generate an explanation using a named locality.

        The predictions ``f(x_S, x_C^(i))`` of every grid point and instance
        are paired with the weights ``locality(x_S^(i), x_S)`` of
        :meth:`LocalityContext.diagonal_weights`; both share the same grid,
        whose last axis is the reference-row (dataset-index) axis.

        Args:
            locality: Name of a locality registered in :attr:`locality_context`
                (``"uniform"``, ``"marginal"``, ``"kernel"`` or a custom one).

        Returns:
            The explanation bundling predictions and locality weights.

        Raises:
            KeyError: If ``locality`` is not registered.
            ValueError: If the locality is not defined over the studied
                features.
        """
        predictions = self.prediction_context.predictions()
        localities = self.locality_context.diagonal_weights(locality, predictions.grid())
        return FGXplanation(predictions=predictions, localities=localities)
