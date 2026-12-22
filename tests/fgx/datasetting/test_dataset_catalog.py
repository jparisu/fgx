from __future__ import annotations

import pytest

from fgx.datasetting import (
    BikeSharingDatasetAsset,
    DatasetAsset,
    PenguinsDatasetAsset,
    SyntheticRegressionDatasetAsset,
    dataset_metadata,
    dataset_names,
    load_dataset,
)
from fgx.datasetting.dataset_catalog import dataset_class

# --- sweet path ---


def test_dataset_names_list_paper_datasets_first() -> None:
    names = dataset_names()

    assert names[:4] == (
        "bike_sharing",
        "penguins",
        "synthetic_regression",
        "synthetic_classification",
    )
    assert set(names) >= {"iris", "wine", "breast_cancer", "diabetes", "toy_regression"}
    assert len(names) == len(set(names))


@pytest.mark.parametrize("name", dataset_names())
def test_every_catalog_dataset_loads_and_credits_its_source(name: str) -> None:
    asset = load_dataset(name)
    metadata = dataset_metadata(name)

    assert isinstance(asset, DatasetAsset)
    assert metadata.name == name
    assert metadata.task == asset.problem_type()
    assert metadata.target == asset.target_column()
    assert metadata.citation != ""
    assert metadata.license != ""
    assert len(asset.feature_dataframe()) == len(asset.target_series()) > 0


def test_dataset_class_returns_the_registered_class() -> None:
    assert dataset_class("bike_sharing") is BikeSharingDatasetAsset
    assert dataset_class("penguins") is PenguinsDatasetAsset


def test_load_dataset_forwards_constructor_arguments() -> None:
    asset = load_dataset("synthetic_regression", scenario="correlation", n=20, rng=0)

    assert isinstance(asset, SyntheticRegressionDatasetAsset)
    assert asset.scenario() == "correlation"
    assert len(asset.feature_dataframe()) == 20


# --- edge cases ---


def test_load_dataset_with_raw_option() -> None:
    asset = load_dataset("bike_sharing", raw=True)

    assert "dteday" in asset.columns()


# --- error cases ---


def test_unknown_dataset_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("mnist")
    with pytest.raises(ValueError, match="Unknown dataset"):
        dataset_metadata("mnist")


def test_load_dataset_rejects_unknown_constructor_argument() -> None:
    with pytest.raises(TypeError):
        load_dataset("penguins", rng=0)
