"""Unit tests for the Penguins dataset asset."""

from __future__ import annotations

import pytest

from fgx.datasetting import PenguinsDatasetAsset as ExportedPenguinsDatasetAsset
from fgx.datasetting.classifying import PenguinsDatasetAsset

# --- sweet path ---


def test_penguins_loads_expected_shape() -> None:
    asset = PenguinsDatasetAsset()
    features = asset.feature_dataframe()
    assert len(features) == 342
    assert list(features.columns) == [
        "island",
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
    ]


def test_penguins_has_three_species() -> None:
    asset = PenguinsDatasetAsset()
    assert asset.class_names() == ["Adelie", "Chinstrap", "Gentoo"]
    assert asset.target_series().value_counts().to_dict() == {
        "Adelie": 151,
        "Gentoo": 123,
        "Chinstrap": 68,
    }


def test_penguins_target_aligned_with_features() -> None:
    asset = PenguinsDatasetAsset()
    assert len(asset.target_series()) == len(asset.feature_dataframe())


def test_penguins_keeps_island_as_text_category() -> None:
    asset = PenguinsDatasetAsset()

    assert sorted(asset.feature_dataframe()["island"].unique()) == ["Biscoe", "Dream", "Torgersen"]
    assert asset.metadata().categorical_features == ("island",)


def test_penguins_metadata_credits_the_authors() -> None:
    metadata = PenguinsDatasetAsset.METADATA

    assert metadata is not None
    assert metadata.license == "CC0-1.0"
    assert "Gorman" in metadata.citation
    assert "Horst" in metadata.citation
    assert "e90081" in metadata.citation


def test_penguins_is_exported_from_the_datasetting_package() -> None:
    assert ExportedPenguinsDatasetAsset is PenguinsDatasetAsset


# --- edge cases ---


def test_penguins_accepts_island_as_target() -> None:
    asset = PenguinsDatasetAsset(target_column="island")

    assert asset.class_names() == ["Biscoe", "Dream", "Torgersen"]
    assert "species" in asset.metadata().categorical_features


# --- error cases ---


def test_penguins_unknown_target_raises() -> None:
    with pytest.raises(ValueError, match="target_column"):
        PenguinsDatasetAsset(target_column="not_a_column")
