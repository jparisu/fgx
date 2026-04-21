"""Top-level context for generating explanation objects."""

from __future__ import annotations

import numpy as np
from pandas import DataFrame

from fgx.coring.configuring import ConfigurationContext
from fgx.coring.FGXplanation import FGXplanation
from fgx.coring.LocalityContext import LocalityContext
from fgx.coring.PredictionContext import PredictionContext
from fgx.mathing.dataholding import HyperPlane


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
        grid = predictions.grid()
        grid_shape = predictions.shape()

        base_dataframe = _base_dataframe(self.configuration_context)
        localities_values = np.empty(grid_shape, dtype=float)
        for dataset_index, point in enumerate(base_dataframe.to_numpy()):
            weights = self.locality_context.weights(locality, np.asarray(point).reshape(-1))
            localities_values[..., dataset_index] = weights._values[..., dataset_index]

        localities = HyperPlane(grid, localities_values)
        return FGXplanation(predictions=predictions, localities=localities)


def _base_dataframe(configuration_context: ConfigurationContext) -> DataFrame:
    """Return the configuration base dataset as a DataFrame."""
    dataset = configuration_context.base_configuration.dataset
    if isinstance(dataset, DataFrame):
        return dataset.copy()

    array_dataset = np.asarray(dataset)
    if array_dataset.ndim == 1:
        array_dataset = array_dataset.reshape(-1, 1)
    return DataFrame(array_dataset, columns=configuration_context.base_configuration.features())
