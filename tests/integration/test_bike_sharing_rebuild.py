"""Integration tests: ``resources/rebuild_bike_sharing.py`` rebuilds the bundled file.

The UCI ``day.csv`` file is not shipped, so the tests build a UCI-style copy by
inverting the bundled file: UCI codes for the labels and, for each measure, the
shortest normalized value whose processed text is the text of the bundled
file. The three days missing from the bundled file are invented from their
neighbors, with the counts the bundled ``cnt_2d_bfr`` column records for them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path

import pandas as pd
import pytest

# ``resources`` is not installed with fgx: import the script from the repository.
_RESOURCES = Path(__file__).resolve().parents[2] / "resources"
if str(_RESOURCES) not in sys.path:
    sys.path.insert(0, str(_RESOURCES))

import rebuild_bike_sharing as rebuilding  # noqa: E402

_BUNDLED = files("fgx.datasetting") / "data" / "bike_sharing_molnar_dataset.csv"
# Neighbor whose weather is copied into each invented day, and its count.
_INVENTED_DAYS = {
    "2011-01-01": ("2011-01-03", "2011-01-03"),
    "2011-01-02": ("2011-01-03", "2011-01-04"),
    "2011-03-10": ("2011-03-09", "2011-03-12"),
}


def _bundled_text() -> str:
    return _BUNDLED.read_text(encoding="utf-8")


def _normalized(text: str, process: Callable[[float], float]) -> str:
    """Shortest decimal whose processed value is written as ``text``."""
    target = float(text)
    for decimals in range(1, 12):
        for guess in _guesses(target, process, decimals):
            if rebuilding.r_number(process(float(guess))) == text:
                return guess
    raise AssertionError(f"no normalized value gives {text}")


def _guesses(target: float, process: Callable[[float], float], decimals: int) -> list[str]:
    scale = process(1.0) - process(0.0)
    center = (target - process(0.0)) / scale
    step = 10.0**-decimals
    return [f"{center + shift * step:.{decimals}f}" for shift in (0, -1, 1)]


def _uci_codes(bundled: pd.DataFrame) -> pd.DataFrame:
    """Turn the labels of the bundled file back into UCI codes."""
    uci = bundled[["instant", "dteday"]].copy()
    for column, (source, labels) in rebuilding.LABELS.items():
        codes = {label: code for code, label in labels.items()}
        uci[source] = bundled[column].astype(str).map(codes)
    for column, (scale, offset) in rebuilding.SCALES.items():
        uci[column] = bundled[column].map(
            lambda text, s=scale, o=offset: _normalized(text, lambda v: v * s + o)
        )
    for column in ("casual", "registered", "cnt"):
        uci[column] = bundled[column]
    return uci[list(rebuilding.UCI_COLUMNS)]


def _invented_day(uci: pd.DataFrame, bundled: pd.DataFrame, day: str) -> dict[str, object]:
    weather_from, count_from = _INVENTED_DAYS[day]
    row = uci.loc[uci["dteday"] == weather_from].iloc[0].to_dict()
    count = int(bundled.loc[bundled["dteday"] == count_from, "cnt_2d_bfr"].iloc[0])
    date = pd.Timestamp(day)
    weekday = (date.day_of_week + 1) % 7
    row.update(
        instant=(date - rebuilding.FIRST_DAY).days + 1,
        dteday=day,
        weekday=weekday,
        workingday=int(weekday not in (0, 6)),
        casual=count // 5,
        registered=count - count // 5,
        cnt=count,
    )
    return row


def _uci_day(bundled: pd.DataFrame) -> pd.DataFrame:
    uci = _uci_codes(bundled)
    invented = [_invented_day(uci, bundled, day) for day in _INVENTED_DAYS]
    day = pd.concat([uci, pd.DataFrame(invented)], ignore_index=True)
    return day.sort_values("instant", ignore_index=True)


@pytest.fixture(scope="module")
def uci_day_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    bundled = pd.read_csv(_BUNDLED, dtype=str)
    for column in ("instant", "casual", "registered", "cnt", "cnt_2d_bfr"):
        bundled[column] = bundled[column].astype(int)
    path = tmp_path_factory.mktemp("uci") / "day.csv"
    _uci_day(bundled).to_csv(path, index=False)
    return path


# --- sweet path ---


def test_rebuild_script_reproduces_the_bundled_file_byte_for_byte(
    uci_day_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "bike_sharing.csv"

    assert rebuilding.main([str(uci_day_csv), "--output", str(output)]) == 0

    assert output.read_bytes() == _BUNDLED.read_bytes()
    assert "Wrote 728 rows" in capsys.readouterr().out


def test_rebuild_gives_the_columns_and_values_of_the_bundled_file(uci_day_csv: Path) -> None:
    table = rebuilding.rebuild(rebuilding.read_uci_day(uci_day_csv))
    bundled = pd.read_csv(_BUNDLED)

    assert list(table.columns) == list(rebuilding.OUTPUT_COLUMNS) == list(bundled.columns)
    assert table.shape == (728, 18)
    pd.testing.assert_series_equal(table["atemp"], bundled["atemp"])
    assert table["yr"].tolist() == bundled["yr"].astype(str).tolist()
    assert rebuilding.to_r_csv(table) == _bundled_text()


# --- edge cases ---


def test_rebuild_of_the_first_days_only_drops_the_two_without_an_earlier_count(
    uci_day_csv: Path,
) -> None:
    first_days = rebuilding.read_uci_day(uci_day_csv).head(5)

    table = rebuilding.rebuild(first_days)

    assert table["dteday"].tolist() == ["2011-01-03", "2011-01-04", "2011-01-05"]
    assert table["cnt_2d_bfr"].tolist() == first_days["cnt"].head(3).tolist()
    assert table["days_since_2011"].tolist() == [2, 3, 4]


def test_r_csv_quotes_text_and_trims_float_digits() -> None:
    table = pd.DataFrame({"name": ['say "hi"'], "count": [3], "value": [0.1 + 0.2]})

    text = rebuilding.to_r_csv(table)

    assert text == '"name","count","value"\n"say ""hi""",3,0.3\n'


def test_r_number_rounds_ties_of_the_15th_digit_as_r_does() -> None:
    value = 0.186957 * 47 - 8

    assert f"{value:.15g}" == "0.786979000000001"
    assert rebuilding.r_number(value) == "0.786979"
    assert rebuilding.r_number(-0.244999999999999) == "-0.244999999999999"
    assert rebuilding.r_number(50.0) == "50"


# --- error cases ---


def test_rebuild_rejects_a_code_without_a_label(uci_day_csv: Path) -> None:
    day = rebuilding.read_uci_day(uci_day_csv)
    day.loc[5, "weathersit"] = 4

    with pytest.raises(ValueError, match="weathersit"):
        rebuilding.rebuild(day)


def test_read_uci_day_rejects_a_file_without_the_uci_columns(tmp_path: Path) -> None:
    path = tmp_path / "hour.csv"
    pd.DataFrame({"temp": [0.5], "atemp": [0.5], "hum": [0.5], "windspeed": [0.1]}).to_csv(
        path, index=False
    )

    with pytest.raises(ValueError, match="missing columns"):
        rebuilding.read_uci_day(path)
