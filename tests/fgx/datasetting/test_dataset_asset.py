from __future__ import annotations

import pandas as pd
import pytest

from fgx.datasetting import (
    ClassificationDatasetAsset,
    DatasetAsset,
    DatasetMetadata,
    RegressionDatasetAsset,
)


def test_dataset_asset_exposes_feature_target_and_full_dataframes() -> None:
    features = pd.DataFrame({"x": [1.0, 2.0], "z": [3.0, 4.0]})
    target = pd.Series([10.0, 20.0], name="target")
    asset = DatasetAsset(
        feature_data=features,
        target_data=target,
        problem="regression",
        target_name="target",
        dataset_name="demo",
    )

    assert asset.feature_dataframe().shape == (2, 2)
    assert asset.target_series().shape == (2,)
    assert asset.full_dataframe().shape == (2, 3)


def test_dataset_asset_reports_columns_target_and_problem() -> None:
    features = pd.DataFrame({"x": [1], "y": [2]})
    target = pd.Series([0], name="label")
    asset = DatasetAsset(
        feature_data=features,
        target_data=target,
        problem="classification",
        target_name="label",
        dataset_name="tiny",
    )

    assert asset.columns() == ["x", "y"]
    assert asset.target_column() == "label"
    assert asset.problem_type() == "classification"
    assert asset.name() == "tiny"


def test_dataset_asset_feature_dataframe_is_returned_as_copy() -> None:
    features = pd.DataFrame({"x": [1.0, 2.0]})
    target = pd.Series([1.0, 2.0], name="target")
    asset = DatasetAsset(
        feature_data=features,
        target_data=target,
        problem="regression",
        target_name="target",
        dataset_name="copy-check",
    )

    returned = asset.feature_dataframe()
    returned.loc[0, "x"] = 100.0

    assert asset.feature_dataframe().loc[0, "x"] == 1.0


def test_dataset_asset_allows_empty_rows_with_consistent_schema() -> None:
    features = pd.DataFrame({"x": pd.Series([], dtype=float)})
    target = pd.Series([], dtype=float, name="target")
    asset = DatasetAsset(
        feature_data=features,
        target_data=target,
        problem="regression",
        target_name="target",
        dataset_name="empty",
    )

    assert asset.feature_dataframe().empty
    assert asset.target_series().empty
    assert list(asset.full_dataframe().columns) == ["x", "target"]


# --- metadata ---


def test_dataset_asset_metadata_describes_plain_user_data() -> None:
    features = pd.DataFrame({"x": [1.0, 2.0], "color": ["red", "blue"], "flag": [True, False]})
    asset = DatasetAsset(
        feature_data=features,
        target_data=pd.Series([0, 1], name="label"),
        problem="classification",
        target_name="label",
        dataset_name="user",
    )

    metadata = asset.metadata()

    assert DatasetAsset.METADATA is None
    assert (metadata.name, metadata.task, metadata.target) == ("user", "classification", "label")
    assert metadata.categorical_features == ("color", "flag")
    assert dict(metadata.cyclic_features) == {}


def test_dataset_asset_metadata_filters_class_metadata_to_present_columns() -> None:
    class DemoAsset(DatasetAsset):
        METADATA = DatasetMetadata(
            name="demo",
            description="Demo.",
            task="regression",
            target="y",
            license="CC0-1.0",
            categorical_features=("code", "missing_column"),
            cyclic_features={"month": 12.0, "weekday": 7.0, "absent": 3.0},
        )

    features = pd.DataFrame({"code": [1, 2], "month": [1, 12], "weekday": ["MON", "TUE"]})
    asset = DemoAsset(
        feature_data=features,
        target_data=pd.Series([1.0, 2.0]),
        problem="regression",
        target_name="y",
        dataset_name="demo",
    )

    metadata = asset.metadata()

    assert metadata.license == "CC0-1.0"
    assert metadata.categorical_features == ("code", "weekday")
    assert dict(metadata.cyclic_features) == {"month": 12.0}


def test_dataset_asset_metadata_of_empty_frame_has_no_features() -> None:
    asset = DatasetAsset(
        feature_data=pd.DataFrame({"x": pd.Series([], dtype=float)}),
        target_data=pd.Series([], dtype=float),
        problem="regression",
        target_name="target",
        dataset_name="empty",
    )

    assert asset.metadata().categorical_features == ()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"problem": "ranking"}, "problem"),
        ({"target_name": ""}, "target_name"),
        ({"dataset_name": ""}, "dataset_name"),
    ],
)
def test_dataset_asset_rejects_invalid_arguments(kwargs: dict[str, str], match: str) -> None:
    arguments: dict[str, str] = {
        "problem": "regression",
        "target_name": "target",
        "dataset_name": "demo",
    }
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=match):
        DatasetAsset(
            feature_data=pd.DataFrame({"x": [1.0]}),
            target_data=pd.Series([1.0]),
            **arguments,  # type: ignore[arg-type]
        )


def test_dataset_asset_rejects_misaligned_target() -> None:
    with pytest.raises(ValueError, match="row count"):
        DatasetAsset(
            feature_data=pd.DataFrame({"x": [1.0, 2.0]}),
            target_data=pd.Series([1.0]),
            problem="regression",
            target_name="target",
            dataset_name="demo",
        )


# --- from_dataframe ---


def test_regression_asset_from_dataframe_splits_target() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": ["a", "b", "a"], "y": [0.5, 1.5, 2.5]})

    asset = RegressionDatasetAsset.from_dataframe(frame, "y", dataset_name="upload")

    assert asset.columns() == ["x", "z"]
    assert asset.target_series().tolist() == [0.5, 1.5, 2.5]
    assert asset.name() == "upload"
    assert asset.problem_type() == "regression"


def test_classification_asset_from_dataframe_keeps_text_labels() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0], "label": ["cat", "dog"]})

    asset = ClassificationDatasetAsset.from_dataframe(frame, "label", class_names=["cat", "dog"])

    assert asset.columns() == ["x"]
    assert asset.class_names() == ["cat", "dog"]
    assert asset.name() == "dataset"


def test_regression_asset_from_dataframe_keeps_text_feature_columns() -> None:
    frame = pd.DataFrame({"city": ["a", "b"], "price": [1.0, 2.0]})

    asset = RegressionDatasetAsset.from_dataframe(frame, "price")

    assert asset.feature_dataframe()["city"].tolist() == ["a", "b"]
    assert asset.metadata().categorical_features == ("city",)


def test_classification_asset_from_dataframe_with_numeric_labels() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "label": [0, 1, 0]})

    asset = ClassificationDatasetAsset.from_dataframe(frame, "label", dataset_name="codes")

    assert asset.class_names() is None
    assert asset.target_series().tolist() == [0, 1, 0]
    assert asset.problem_type() == "classification"


def test_classification_asset_from_dataframe_with_single_row() -> None:
    asset = ClassificationDatasetAsset.from_dataframe(
        pd.DataFrame({"x": [1.0], "label": ["only"]}), "label"
    )

    assert asset.target_series().tolist() == ["only"]


def test_from_dataframe_accepts_empty_frame_with_columns() -> None:
    frame = pd.DataFrame({"x": pd.Series([], dtype=float), "y": pd.Series([], dtype=float)})

    asset = RegressionDatasetAsset.from_dataframe(frame, "y")

    assert asset.feature_dataframe().empty


@pytest.mark.parametrize(
    ("frame", "target", "match"),
    [
        (pd.DataFrame({"x": [1.0]}), "y", "not a column"),
        (pd.DataFrame({"y": [1.0]}), "y", "feature column"),
        (pd.DataFrame({"x": [1.0], "y": ["text"]}), "y", "numeric"),
    ],
)
def test_regression_asset_from_dataframe_rejects_bad_frames(
    frame: pd.DataFrame, target: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        RegressionDatasetAsset.from_dataframe(frame, target)


def test_classification_asset_from_dataframe_rejects_missing_target() -> None:
    with pytest.raises(ValueError, match="not a column"):
        ClassificationDatasetAsset.from_dataframe(pd.DataFrame({"x": [1.0]}), "label")
