"""Unit tests for the Penguins dataset asset."""

from __future__ import annotations

from fgx.datasetting.classifying import PenguinsDatasetAsset


def test_penguins_loads_expected_shape() -> None:
    asset = PenguinsDatasetAsset()
    features = asset.feature_dataframe()
    assert len(features) == 342
    assert "island" in features.columns
    assert "bill_length_mm" in features.columns


def test_penguins_has_three_species() -> None:
    asset = PenguinsDatasetAsset()
    assert asset.class_names() == ["Adelie", "Chinstrap", "Gentoo"]


def test_penguins_target_aligned_with_features() -> None:
    asset = PenguinsDatasetAsset()
    assert len(asset.target_series()) == len(asset.feature_dataframe())


def test_penguins_unknown_target_raises() -> None:
    import pytest

    with pytest.raises(ValueError):
        PenguinsDatasetAsset(target_column="not_a_column")
