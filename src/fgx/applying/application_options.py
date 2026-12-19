"""Choices offered by the command line and the web app: datasets, models, techniques."""

from __future__ import annotations

from typing import Any

from fgx._version import __version__
from fgx.applying._shared import (
    ONE_CLASS_TECHNIQUES,
    PROBLEM_TYPES,
    TECHNIQUES,
    dataset_label,
    json_value,
    model_label,
)
from fgx.applying.ApplicationConfiguration import ApplicationConfiguration
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting import MODEL_PRESETS, dataset_metadata, dataset_names
from fgx.datasetting.modeling import default_hyperparameters


def application_options() -> dict[str, Any]:
    """Return every choice of an application run, with the default settings.

    The mapping has these keys:

    - ``version``: the fgx version;
    - ``datasets``: one mapping per bundled dataset with ``name``, ``label``,
      ``task``, ``target``, ``description`` and ``credit``;
    - ``models``: one mapping per model preset with ``name``, ``label`` and
      ``parameters``, the default hyperparameters for ``"regression"`` and for
      ``"classification"``;
    - ``techniques``: for ``"regression"`` and ``"classification"``, one
      mapping per technique with ``name``, ``label``, ``default`` (used when
      no technique is chosen) and ``one_class`` (it draws the single class
      chosen by ``class_name``; always false for regression);
    - ``kernels``: the base kernels of the l-PDP;
    - ``defaults``: the default configuration mapping (see
      :meth:`ApplicationConfiguration.to_mapping`).

    Returns:
        The JSON-ready mapping.
    """
    return {
        "version": __version__,
        "datasets": [_dataset_option(name) for name in dataset_names()],
        "models": [_model_option(preset) for preset in MODEL_PRESETS],
        "techniques": {
            problem_type: [
                {
                    "name": name,
                    "label": label,
                    "default": default,
                    "one_class": problem_type == "classification" and name in ONE_CLASS_TECHNIQUES,
                }
                for name, label, default in TECHNIQUES[problem_type]
            ]
            for problem_type in PROBLEM_TYPES
        },
        "kernels": list(NumericalFeatureConfiguration.KERNELS),
        "defaults": ApplicationConfiguration().to_mapping(),
    }


def _dataset_option(name: str) -> dict[str, Any]:
    """Return the option of one bundled dataset."""
    metadata = dataset_metadata(name)
    return {
        "name": name,
        "label": dataset_label(name),
        "task": metadata.task,
        "target": metadata.target,
        "description": metadata.description,
        "credit": metadata.credit(),
    }


def _model_option(preset: str) -> dict[str, Any]:
    """Return the option of one model preset, with its default hyperparameters per task."""
    return {
        "name": preset,
        "label": model_label(preset),
        "parameters": {
            problem_type: json_value(default_hyperparameters(preset, problem_type))
            for problem_type in PROBLEM_TYPES
        },
    }
