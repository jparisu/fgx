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
    :class:`FGXplanation` objects.
    """

    def __init__(self, configuration_context: ConfigurationContext) -> None:
        """Initialize the explanation context.

        Args:
            configuration_context: Configuration context describing the model,
                reference dataset, and studied feature values.
        """
        self.configuration_context = configuration_context
        self.locality_context = LocalityContext(configuration_context)
        self.prediction_context = PredictionContext(configuration_context)

    def generate(self, locality: str) -> FGXplanation:
        """Generate an explanation using a named locality.

        The named locality is applied row-wise against the original dataset:
        the last grid axis identifies which reference row each virtual point
        originated from, and the generated localities align with that same
        dataset-index axis.
        """
        predictions = self.prediction_context.predictions()
        localities = self.locality_context.diagonal_weights(locality, predictions.grid())
        return FGXplanation(predictions=predictions, localities=localities)
