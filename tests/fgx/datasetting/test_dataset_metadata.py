from __future__ import annotations

import dataclasses

import pytest

from fgx.datasetting import DatasetMetadata


def _metadata(**overrides: object) -> DatasetMetadata:
    values: dict[str, object] = {
        "name": "demo",
        "description": "A demo dataset.",
        "task": "regression",
        "target": "y",
    }
    values.update(overrides)
    return DatasetMetadata(**values)  # type: ignore[arg-type]


# --- sweet path ---


def test_metadata_keeps_given_fields_and_defaults() -> None:
    metadata = _metadata(citation="Someone (2020).", license="CC0-1.0")

    assert metadata.name == "demo"
    assert metadata.citation == "Someone (2020)."
    assert metadata.license == "CC0-1.0"
    assert metadata.categorical_features == ()
    assert dict(metadata.cyclic_features) == {}


def test_metadata_normalizes_feature_fields() -> None:
    metadata = _metadata(categorical_features=["a", "b"], cyclic_features={"m": 12})

    assert metadata.categorical_features == ("a", "b")
    assert metadata.cyclic_features["m"] == 12.0
    assert isinstance(metadata.cyclic_features["m"], float)


def test_metadata_credit_joins_the_filled_fields() -> None:
    metadata = _metadata(
        citation="Author (2000). Title.",
        license="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        source_url="https://example.org/data",
        changes="Columns renamed.",
    )

    assert metadata.credit().splitlines() == [
        "Author (2000). Title.",
        "License: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)",
        "Source: https://example.org/data",
        "Changes: Columns renamed.",
    ]


def test_metadata_instances_compare_by_value() -> None:
    assert _metadata(cyclic_features={"m": 12.0}) == _metadata(cyclic_features={"m": 12})


# --- edge cases ---


def test_metadata_credit_is_empty_without_credit_fields() -> None:
    assert _metadata().credit() == ""


def test_metadata_is_immutable_including_cyclic_mapping() -> None:
    source = {"m": 12.0}
    metadata = _metadata(cyclic_features=source)
    source["m"] = 1.0

    assert metadata.cyclic_features["m"] == 12.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        metadata.name = "other"  # type: ignore[misc]
    with pytest.raises(TypeError):
        metadata.cyclic_features["m"] = 3.0  # type: ignore[index]


# --- error cases ---


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"name": ""}, "name"),
        ({"task": "ranking"}, "task"),
        ({"target": ""}, "target"),
        ({"cyclic_features": {"m": 0.0}}, "period"),
        ({"cyclic_features": {"m": float("inf")}}, "period"),
        ({"categorical_features": ("m",), "cyclic_features": {"m": 12.0}}, "both"),
    ],
)
def test_metadata_rejects_invalid_values(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _metadata(**overrides)
