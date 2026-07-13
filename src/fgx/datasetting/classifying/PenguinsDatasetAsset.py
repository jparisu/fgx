"""Palmer Penguins dataset asset backed by a repository CSV resource."""

from __future__ import annotations

from pathlib import Path

from pandas import read_csv

from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset


class PenguinsDatasetAsset(ClassificationDatasetAsset):
    """Load the Palmer Penguins classification dataset from resources.

    The bundled CSV holds the 342 complete instances with features ``island``,
    ``bill_length_mm``, ``bill_depth_mm``, ``flipper_length_mm`` and
    ``body_mass_g``, and ``species`` as the target.
    """

    def __init__(self, target_column: str = "species") -> None:
        resource_path = Path(__file__).resolve().parents[4] / "resources" / "penguins_dataset.csv"
        dataframe = read_csv(resource_path)
        if target_column not in dataframe.columns:
            raise ValueError(f"Unknown target_column '{target_column}'")

        feature_data = dataframe.drop(columns=[target_column])
        target_data = dataframe[target_column]
        super().__init__(
            feature_data=feature_data,
            target_data=target_data,
            target_name=target_column,
            dataset_name="penguins",
            class_names=sorted(str(value) for value in target_data.unique()),
        )
