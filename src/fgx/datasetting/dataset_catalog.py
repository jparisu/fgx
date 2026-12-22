"""Catalog of the dataset assets that ship with fgx, by name.

The command-line interface and the web app list the datasets with
:func:`dataset_names` and :func:`dataset_metadata`, and load one with
:func:`load_dataset`. The names are the ``name`` field of each asset's
:class:`~fgx.datasetting.DatasetMetadata`.
"""

from __future__ import annotations

from typing import Any

from fgx.datasetting.classifying import (
    BreastCancerDatasetAsset,
    IrisDatasetAsset,
    PenguinsDatasetAsset,
    SyntheticClassificationDatasetAsset,
    ToyClassificationDatasetAsset,
    WineDatasetAsset,
)
from fgx.datasetting.DatasetAsset import DatasetAsset
from fgx.datasetting.DatasetMetadata import DatasetMetadata
from fgx.datasetting.regressing import (
    BikeSharingDatasetAsset,
    DiabetesDatasetAsset,
    SyntheticRegressionDatasetAsset,
    ToyRegressionDatasetAsset,
)

_ASSET_CLASSES: tuple[type[DatasetAsset], ...] = (
    BikeSharingDatasetAsset,
    PenguinsDatasetAsset,
    SyntheticRegressionDatasetAsset,
    SyntheticClassificationDatasetAsset,
    ToyRegressionDatasetAsset,
    ToyClassificationDatasetAsset,
    IrisDatasetAsset,
    WineDatasetAsset,
    BreastCancerDatasetAsset,
    DiabetesDatasetAsset,
)


def _catalog() -> dict[str, type[DatasetAsset]]:
    """Return the asset classes keyed by their metadata name.

    Returns:
        Mapping from dataset name to asset class, in catalog order.
    """
    catalog: dict[str, type[DatasetAsset]] = {}
    for asset_class in _ASSET_CLASSES:
        metadata = asset_class.METADATA
        if metadata is not None:
            catalog[metadata.name] = asset_class
    return catalog


def dataset_names() -> tuple[str, ...]:
    """Return the names of every dataset in the catalog.

    Returns:
        Names such as ``"bike_sharing"`` and ``"penguins"``: the paper's real
        datasets first, then the synthetic ones, then the scikit-learn ones.
    """
    return tuple(_catalog())


def dataset_class(name: str) -> type[DatasetAsset]:
    """Return the asset class registered under a name.

    Args:
        name: Dataset name.

    Returns:
        The asset class.

    Raises:
        ValueError: If the name is unknown.
    """
    catalog = _catalog()
    if name not in catalog:
        raise ValueError(f"Unknown dataset '{name}': choose one of {tuple(catalog)}")
    return catalog[name]


def dataset_metadata(name: str) -> DatasetMetadata:
    """Return the class metadata (credits, license, columns) of a dataset.

    Args:
        name: Dataset name.

    Returns:
        The metadata.

    Raises:
        ValueError: If the name is unknown.
    """
    metadata = dataset_class(name).METADATA
    if metadata is None:  # pragma: no cover - every catalog class sets METADATA
        raise ValueError(f"dataset '{name}' has no metadata")
    return metadata


def load_dataset(name: str, **kwargs: Any) -> DatasetAsset:
    """Instantiate a dataset asset by name.

    Args:
        name: Dataset name.
        **kwargs: Arguments of the asset constructor, for example
            ``scenario="correlation"`` and ``rng=0`` for
            ``"synthetic_regression"``.

    Returns:
        The asset instance.

    Raises:
        ValueError: If the name is unknown or the asset rejects the arguments.
        TypeError: If an argument is not accepted by the asset constructor.
    """
    return dataset_class(name)(**kwargs)
