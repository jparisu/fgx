"""Bike-sharing dataset asset backed by a CSV file bundled with fgx."""

from __future__ import annotations

from typing import ClassVar

from pandas import DataFrame, Series

from fgx.datasetting._shared import read_bundled_csv
from fgx.datasetting.DatasetMetadata import DatasetMetadata
from fgx.datasetting.regressing.RegressionDatasetAsset import RegressionDatasetAsset

_FILENAME = "bike_sharing_molnar_dataset.csv"
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_WEEKDAYS = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")


class BikeSharingDatasetAsset(RegressionDatasetAsset):
    """Daily bike rentals of the Capital Bikeshare system (2011-2012).

    The data is the UCI *Bike Sharing* dataset of Fanaee-T and Gama (2013) in
    the processed form of C. Molnar's *Interpretable Machine Learning* book,
    bundled with fgx as a CSV file (728 days). The paper uses it in its
    experiments section. ``temp`` is in degrees Celsius and ``hum`` in
    percent; ``atemp``, the felt temperature, is the UCI value ``a`` rescaled
    as ``34 a + 16``, not degrees Celsius.

    By default the asset prepares the data for explanation:

    - the target is ``cnt`` (daily rentals);
    - the features are the 12 weather and calendar columns in
      :attr:`DEFAULT_FEATURES`;
    - :attr:`EXCLUDED_COLUMNS` are dropped: ``casual`` and ``registered`` add
      up exactly to ``cnt`` and ``cnt_2d_bfr`` is ``cnt`` two days earlier, so
      all three leak the target; ``instant`` is a row identifier and
      ``dteday`` the date string;
    - ``mnth`` is encoded as ``1..12`` (January = 1) and ``weekday`` as
      ``0..6`` (Sunday = 0, as in the UCI release), so both can use a cyclic
      kernel (periods 12 and 7). ``season``, ``holiday``, ``workday`` and
      ``weather`` stay as text categories.

    With ``raw=True`` every column of the CSV file except the target is
    returned unchanged.

    Args:
        target_column: Target column. Without ``raw`` it must be one of
            ``"cnt"``, ``"casual"`` or ``"registered"``; with ``raw`` it can
            be any column of the file.
        raw: Return the columns of the CSV file as they are.

    Raises:
        ValueError: If ``target_column`` is not allowed.
    """

    DEFAULT_FEATURES: ClassVar[tuple[str, ...]] = (
        "season",
        "yr",
        "mnth",
        "holiday",
        "weekday",
        "workday",
        "weather",
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "days_since_2011",
    )
    EXCLUDED_COLUMNS: ClassVar[tuple[str, ...]] = (
        "instant",
        "dteday",
        "casual",
        "registered",
        "cnt_2d_bfr",
    )
    TARGETS: ClassVar[tuple[str, ...]] = ("cnt", "casual", "registered")
    METADATA: ClassVar[DatasetMetadata | None] = DatasetMetadata(
        name="bike_sharing",
        description=(
            "Daily count of rented bikes of the Capital Bikeshare system "
            "(Washington D.C.) in 2011 and 2012, with calendar and weather "
            "information. Regression task: predict the daily rentals."
        ),
        task="regression",
        target="cnt",
        source_url="https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
        citation=(
            "Fanaee-T, H. and Gama, J. (2013). Event labeling combining ensemble "
            "detectors and background knowledge. Progress in Artificial Intelligence, "
            "pp. 1-15. Springer Berlin Heidelberg. doi:10.1007/s13748-013-0040-3. "
            "Processed version from Molnar, C. Interpretable Machine Learning "
            "(https://github.com/christophM/interpretable-ml-book)."
        ),
        license="CC-BY-4.0 (UCI original)",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        changes=(
            "Molnar's processing of the UCI day.csv file: temp, hum and windspeed "
            "de-normalized to their original scales, atemp rescaled as 34*a + 16 (not "
            "degrees Celsius; the UCI scale would be 66*a - 16), yr recoded from 0/1 to "
            "2011/2012, text labels for the categories, workingday and weathersit renamed "
            "to workday and weather, days_since_2011 and cnt_2d_bfr added, and the days "
            "2011-01-01, 2011-01-02 and 2011-03-10 absent. fgx ships that file unchanged. "
            "By default the asset drops instant, dteday, casual, registered and cnt_2d_bfr "
            "and encodes mnth (1-12) and weekday (0-6, Sunday = 0) as integers."
        ),
        categorical_features=("season", "holiday", "workday", "weather"),
        cyclic_features={"mnth": 12.0, "weekday": 7.0},
    )

    def __init__(self, target_column: str = "cnt", *, raw: bool = False) -> None:
        """Initialize the asset (see the class docstring)."""
        dataframe = read_bundled_csv(_FILENAME)
        if raw:
            if target_column not in dataframe.columns:
                raise ValueError(f"Unknown target_column '{target_column}'")
            feature_data = dataframe.drop(columns=[target_column])
        else:
            if target_column not in self.TARGETS:
                raise ValueError(
                    f"Unknown target_column '{target_column}': choose one of {self.TARGETS}, "
                    "or pass raw=True to use any column of the file"
                )
            feature_data = _prepare_features(dataframe, list(self.DEFAULT_FEATURES))

        super().__init__(
            feature_data=feature_data,
            target_data=dataframe[target_column],
            target_name=target_column,
            dataset_name="bike_sharing",
        )


def _prepare_features(dataframe: DataFrame, features: list[str]) -> DataFrame:
    """Select the default features and encode the month and weekday labels.

    Args:
        dataframe: Raw CSV contents.
        features: Feature columns to keep, in order.

    Returns:
        The feature dataframe with ``mnth`` in ``1..12`` and ``weekday`` in
        ``0..6``.
    """
    prepared = dataframe[features].copy()
    prepared["mnth"] = _encode_labels(prepared["mnth"], _MONTHS, first_code=1)
    prepared["weekday"] = _encode_labels(prepared["weekday"], _WEEKDAYS, first_code=0)
    return prepared


def _encode_labels(column: Series, labels: tuple[str, ...], *, first_code: int) -> Series:
    """Map text labels to consecutive integer codes.

    Args:
        column: Column of text labels.
        labels: Every expected label, in code order.
        first_code: Code of the first label.

    Returns:
        Integer codes.

    Raises:
        ValueError: If the column holds a label outside ``labels``.
    """
    mapping = {label: first_code + index for index, label in enumerate(labels)}
    codes = column.map(mapping)
    if codes.isna().any():
        unknown = sorted(set(column[codes.isna()].astype(str)))
        raise ValueError(f"unexpected labels in column '{column.name}': {unknown}")
    return codes.astype(int)
