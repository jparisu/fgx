from __future__ import annotations

import numpy as np
import pytest

from fgx.datasetting.regressing import BikeSharingDatasetAsset

# --- sweet path ---


def test_bike_sharing_asset_loads_bundled_dataset() -> None:
    asset = BikeSharingDatasetAsset()

    assert asset.problem_type() == "regression"
    assert asset.feature_dataframe().shape == (728, 12)
    assert asset.name() == "bike_sharing"


def test_bike_sharing_asset_uses_default_target_column() -> None:
    asset = BikeSharingDatasetAsset()

    assert asset.target_column() == "cnt"
    assert asset.target_column() in asset.full_dataframe().columns


def test_bike_sharing_default_features_exclude_leaking_and_identifier_columns() -> None:
    asset = BikeSharingDatasetAsset()

    assert asset.columns() == list(BikeSharingDatasetAsset.DEFAULT_FEATURES)
    for column in ("casual", "registered", "cnt_2d_bfr", "instant", "dteday", "cnt"):
        assert column not in asset.columns()


def test_bike_sharing_excluded_columns_really_leak_the_target() -> None:
    raw = BikeSharingDatasetAsset(raw=True).full_dataframe()

    np.testing.assert_array_equal(raw["casual"] + raw["registered"], raw["cnt"])
    by_date = raw.set_index(raw["dteday"].astype("datetime64[ns]"))["cnt"]
    lagged = by_date.shift(2, freq="D").reindex(by_date.index)
    known = lagged.notna()
    np.testing.assert_array_equal(
        raw["cnt_2d_bfr"].to_numpy()[known.to_numpy()], lagged[known].to_numpy()
    )


def test_bike_sharing_encodes_month_and_weekday_as_cyclic_integers() -> None:
    features = BikeSharingDatasetAsset().feature_dataframe()
    raw = BikeSharingDatasetAsset(raw=True).feature_dataframe()

    assert sorted(features["mnth"].unique().tolist()) == list(range(1, 13))
    assert sorted(features["weekday"].unique().tolist()) == list(range(7))
    assert (features.loc[raw["mnth"] == "JAN", "mnth"] == 1).all()
    assert (features.loc[raw["weekday"] == "SUN", "weekday"] == 0).all()
    assert (features.loc[raw["weekday"] == "SAT", "weekday"] == 6).all()


def test_bike_sharing_metadata_declares_categorical_and_cyclic_features() -> None:
    metadata = BikeSharingDatasetAsset().metadata()

    assert metadata.categorical_features == ("season", "holiday", "workday", "weather")
    assert dict(metadata.cyclic_features) == {"mnth": 12.0, "weekday": 7.0}
    assert metadata.license.startswith("CC-BY-4.0")
    assert "Fanaee-T" in metadata.citation
    assert "Molnar" in metadata.citation


def test_bike_sharing_metadata_changes_match_the_atemp_and_yr_columns() -> None:
    asset = BikeSharingDatasetAsset(raw=True)
    changes = asset.metadata().changes
    raw = asset.full_dataframe()

    assert "atemp rescaled as 34*a + 16" in changes
    assert "yr recoded from 0/1 to 2011/2012" in changes
    # Undoing 34*a + 16 gives back UCI-style values with at most 7 decimals.
    uci_atemp = (raw["atemp"] - 16) / 34 * 1e7
    np.testing.assert_allclose(uci_atemp, uci_atemp.round(), atol=1e-4)
    assert sorted(raw["yr"].unique().tolist()) == [2011, 2012]


def test_bike_sharing_accepts_other_rental_counts_as_target() -> None:
    asset = BikeSharingDatasetAsset(target_column="casual")

    assert asset.target_column() == "casual"
    assert "cnt" not in asset.columns()


def test_bike_sharing_raw_frame_keeps_every_file_column() -> None:
    asset = BikeSharingDatasetAsset(raw=True)

    assert asset.feature_dataframe().shape == (728, 17)
    assert asset.feature_dataframe()["mnth"].iloc[0] == "JAN"


# --- edge cases ---


def test_bike_sharing_raw_frame_accepts_any_column_as_target() -> None:
    asset = BikeSharingDatasetAsset(target_column="cnt_2d_bfr", raw=True)

    assert asset.target_column() == "cnt_2d_bfr"
    assert "cnt" in asset.columns()


def test_bike_sharing_raw_metadata_drops_cyclic_text_columns() -> None:
    metadata = BikeSharingDatasetAsset(raw=True).metadata()

    assert dict(metadata.cyclic_features) == {}
    assert "mnth" in metadata.categorical_features
    assert "dteday" in metadata.categorical_features


# --- error cases ---


def test_bike_sharing_asset_raises_for_unknown_target_column() -> None:
    with pytest.raises(ValueError, match="target_column"):
        BikeSharingDatasetAsset(target_column="unknown_target")


def test_bike_sharing_rejects_derived_column_as_target_without_raw() -> None:
    with pytest.raises(ValueError, match="raw=True"):
        BikeSharingDatasetAsset(target_column="cnt_2d_bfr")


def test_bike_sharing_raw_raises_for_unknown_target_column() -> None:
    with pytest.raises(ValueError, match="target_column"):
        BikeSharingDatasetAsset(target_column="unknown_target", raw=True)


_MOLNAR_FEATURES = [
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workday",
    "weather",
    "temp",
    "hum",
    "windspeed",
    "days_since_2011",
]


def test_bike_sharing_keeps_the_chosen_features_in_their_order() -> None:
    asset = BikeSharingDatasetAsset(features=_MOLNAR_FEATURES)

    frame = asset.feature_dataframe()

    assert list(frame.columns) == _MOLNAR_FEATURES
    assert frame["mnth"].tolist()[:3] == [1, 1, 1]
    assert "atemp" not in asset.metadata().cyclic_features


def test_bike_sharing_feature_subset_without_calendar_codes_edge_case() -> None:
    asset = BikeSharingDatasetAsset(features=["temp", "hum"])

    assert list(asset.feature_dataframe().columns) == ["temp", "hum"]
    assert asset.metadata().cyclic_features == {}
    assert asset.metadata().categorical_features == ()


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"features": ["temp", "casual"]}, "features must name columns"),
        ({"features": []}, "features must name columns"),
        ({"features": ["temp"], "raw": True}, "raw=True"),
    ],
)
def test_bike_sharing_rejects_unknown_empty_or_raw_feature_choices(
    options: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        BikeSharingDatasetAsset(**options)  # type: ignore[arg-type]
