"""Palmer Penguins dataset asset backed by a CSV file bundled with fgx."""

from __future__ import annotations

from typing import ClassVar

from fgx.datasetting._shared import read_bundled_csv
from fgx.datasetting.classifying.ClassificationDatasetAsset import ClassificationDatasetAsset
from fgx.datasetting.DatasetMetadata import DatasetMetadata

_FILENAME = "penguins_dataset.csv"


class PenguinsDatasetAsset(ClassificationDatasetAsset):
    """Palmer Penguins: body measurements of three penguin species.

    Data of Gorman, Williams and Fraser (2014), distributed by the
    ``palmerpenguins`` package of Horst, Hill and Gorman (2020) and bundled
    with fgx as a CSV file. The file holds the 342 penguins with complete body
    measurements: features ``island`` (text category), ``bill_length_mm``,
    ``bill_depth_mm``, ``flipper_length_mm`` and ``body_mass_g``, and
    ``species`` as the target. The paper uses it in its experiments section.

    Args:
        target_column: Column used as the classification target.

    Raises:
        ValueError: If ``target_column`` is not a column of the file.
    """

    METADATA: ClassVar[DatasetMetadata | None] = DatasetMetadata(
        name="penguins",
        description=(
            "Body measurements of 342 adult penguins of three species (Adelie, "
            "Chinstrap, Gentoo) observed on three islands of the Palmer Archipelago, "
            "Antarctica. Classification task: predict the species."
        ),
        task="classification",
        target="species",
        source_url="https://allisonhorst.github.io/palmerpenguins/",
        citation=(
            "Gorman, K. B., Williams, T. D. and Fraser, W. R. (2014). Ecological sexual "
            "dimorphism and environmental variability within a community of Antarctic "
            "penguins (genus Pygoscelis). PLoS ONE, 9(3), e90081. "
            "doi:10.1371/journal.pone.0090081. "
            "Horst, A. M., Hill, A. P. and Gorman, K. B. (2020). palmerpenguins: Palmer "
            "Archipelago (Antarctica) penguin data. R package. doi:10.5281/zenodo.3960218."
        ),
        license="CC0-1.0",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        changes=(
            "Compared with the palmerpenguins 'penguins' table (344 rows), the bundled "
            "file keeps the 342 rows with complete body measurements and drops the sex "
            "and year columns. fgx ships that file unchanged."
        ),
        categorical_features=("island",),
    )

    def __init__(self, target_column: str = "species") -> None:
        """Initialize the asset (see the class docstring)."""
        dataframe = read_bundled_csv(_FILENAME)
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
