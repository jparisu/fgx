from __future__ import annotations

import pytest

from fgx.datasetting.regressing import BikeSharingDatasetAsset


def test_bike_sharing_asset_loads_repository_dataset() -> None:
    asset = BikeSharingDatasetAsset()

    assert asset.problem_type() == "regression"
    assert asset.feature_dataframe().shape[0] > 0


def test_bike_sharing_asset_uses_default_target_column() -> None:
    asset = BikeSharingDatasetAsset()

    assert asset.target_column() == "cnt"
    assert asset.target_column() in asset.full_dataframe().columns


def test_bike_sharing_asset_accepts_alternative_target_column() -> None:
    asset = BikeSharingDatasetAsset(target_column="cnt_2d_bfr")

    assert asset.target_column() == "cnt_2d_bfr"


def test_bike_sharing_asset_raises_for_unknown_target_column() -> None:
    with pytest.raises(ValueError, match="target_column"):
        BikeSharingDatasetAsset(target_column="unknown_target")
