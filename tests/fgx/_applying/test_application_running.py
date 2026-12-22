"""Unit tests for run_application and the scripts it writes."""

from __future__ import annotations

import contextlib
import io
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fgx._applying import ApplicationConfiguration, read_table, run_application

PNG = b"\x89PNG"

# Settings that keep every run well under a second.
FAST: dict[str, Any] = {
    "model_parameters": {"n_estimators": 10},
    "grid_size": 8,
    "explain_rows": 40,
    "dpi": 30,
}


def _configuration(**settings: Any) -> ApplicationConfiguration:
    return ApplicationConfiguration(**{**FAST, **settings})


def _shapes(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """A small upload: a numeric and a text feature, a 0/1 flag and a class label."""
    rng = np.random.default_rng(seed)
    size = rng.normal(size=n).round(3)
    color = rng.choice(["red", "blue", "green"], n)
    flag = rng.integers(0, 2, n)
    label = np.where(size + (color == "red") > 0.5, "big", "small")
    return pd.DataFrame({"size": size, "color": color, "flag": flag, "label": label})


def _run_script(code: str, directory: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run a written script in ``directory`` and return what it printed."""
    monkeypatch.chdir(directory)
    script = directory / "script.py"
    script.write_text(code, encoding="utf-8")
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        runpy.run_path(str(script), run_name="__main__")
    return printed.getvalue()


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------


def test_bundled_regression_run_explains_the_paper_features() -> None:
    result = run_application(_configuration())

    assert result.image.startswith(PNG)
    assert (result.media_type, result.format) == ("image/png", "png")
    assert (result.problem_type, result.target, result.model) == (
        "regression",
        "cnt",
        "random_forest",
    )
    assert result.features == ("temp", "hum", "mnth")
    assert result.metric_name == "R2"
    assert result.test_score is not None and 0.5 < result.test_score <= 1.0
    assert (result.n_rows, result.n_train + result.n_test) == (728, 728)
    assert result.class_names == ()
    assert "Fanaee-T" in result.credit
    assert any("the paper explains" in note for note in result.warnings)
    assert any("random sample of 40" in note for note in result.warnings)
    assert result.elapsed_seconds > 0


def test_bundled_classification_run_with_a_class_and_techniques() -> None:
    result = run_application(
        _configuration(
            dataset="penguins",
            features=["bill_length_mm", "island"],
            techniques=["PDP", "l-PDP-class"],
            class_name="Gentoo",
            format="svg",
        )
    )

    assert result.image.lstrip().startswith(b"<?xml")
    assert result.media_type == "image/svg+xml"
    assert result.problem_type == "classification"
    assert result.class_names == ("Adelie", "Chinstrap", "Gentoo")
    assert result.metric_name == "accuracy"
    assert result.features == ("bill_length_mm", "island")


def test_table_run_infers_the_task_and_the_column_types() -> None:
    table = _shapes()
    table.loc[0, "label"] = None
    table.loc[1, "size"] = np.nan

    result = run_application(_configuration(dataset=None, target="label", explain_rows=None), table)

    assert result.problem_type == "classification"
    assert result.class_names == ("big", "small")
    assert result.credit == ""
    assert result.n_rows == 119
    notes = " ".join(result.warnings)
    assert "Removed 1 row without a value of the target 'label'" in notes
    assert "Filled 1 missing value in 'size'" in notes
    assert "No features chosen" in notes
    assert "flag" in result.python_code  # a 0/1 flag is categorical for the model
    assert 'categorical_features=["flag"]' in result.python_code


def test_automatic_features_are_the_ones_the_model_uses_most() -> None:
    rng = np.random.default_rng(1)
    table = pd.DataFrame(
        {
            "noise": rng.normal(size=200),
            "signal": rng.normal(size=200),
            "constant": np.ones(200),
            "weak": rng.normal(size=200),
        }
    )
    table["y"] = 5.0 * table["signal"] + 0.5 * table["weak"]

    result = run_application(
        _configuration(dataset=None, target="y", model="linear", model_parameters={}), table
    )

    assert result.features[0] == "signal"
    assert "constant" not in result.features
    assert len(result.features) == 3


def test_bounded_kernel_gaps_are_reported() -> None:
    result = run_application(
        _configuration(features=["windspeed"], kernel="uniform", bandwidth_factor=0.1, grid_size=50)
    )

    assert any("undefined at" in note and "windspeed" in note for note in result.warnings)


def test_run_without_test_rows_has_no_score_edge_case() -> None:
    result = run_application(
        _configuration(
            dataset="iris", test_size=0.0, explain_split="all", features=["petal length (cm)"]
        )
    )

    assert result.test_score is None
    assert (result.n_rows, result.n_train, result.n_test) == (150, 150, 0)
    assert result.class_names == ("setosa", "versicolor", "virginica")


def test_max_rows_samples_before_fitting_edge_case() -> None:
    result = run_application(
        _configuration(dataset="synthetic_regression", max_rows=50, features=["x1"])
    )

    assert result.n_rows == 50
    assert any("random sample of 50 of the 500 rows" in note for note in result.warnings)


def test_integer_float_class_labels_become_integers_edge_case() -> None:
    table = _shapes()
    table["label"] = np.where(table["label"] == "big", 1.0, 0.0)
    table.loc[0, "label"] = np.nan

    result = run_application(_configuration(dataset=None, target="label"), table)

    assert result.problem_type == "classification"
    assert result.class_names == ("0", "1")


@pytest.mark.plotly
def test_html_format_uses_plotly() -> None:
    pytest.importorskip("plotly")

    result = run_application(_configuration(features=["temp"], format="html"))

    assert result.media_type == "text/html"
    assert b"<html" in result.image[:500].lower()
    assert 'backend="plotly"' in result.python_code


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"target": "nope"}, "Unknown target"),
        ({"features": ["nope"]}, "Unknown feature"),
        ({"features": ["cnt"]}, "cannot be explained"),
        ({"drop_columns": ["cnt"]}, "cannot be dropped"),
        ({"drop_columns": ["nope"]}, "Cannot drop unknown"),
        ({"categorical_features": ["nope"]}, "categorical_features names unknown"),
        ({"cyclic_features": {"season": 4}}, "hold text"),
        ({"features": ["temp"], "class_name": "a"}, "only applies to classification"),
        ({"features": ["temp"], "techniques": ["class-dist"]}, "not regression techniques"),
        ({"features": ["temp"], "model_parameters": {"rng": 1}}, "not model hyperparameters"),
        ({"features": ["temp"], "model_parameters": {"depth": 3}}, "does not accept"),
        ({"target": "season", "task": "regression"}, "holds text"),
        ({"target": "temp", "task": "classification"}, "too many classes"),
    ],
)
def test_run_rejects_settings_that_do_not_fit_the_data(
    settings: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        run_application(_configuration(**settings))


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"features": ["size"], "class_name": "huge"}, "not a class of the model"),
        ({"features": ["size"], "techniques": ["class-violin"]}, "only draw categorical"),
        ({"features": ["flag"], "categorical_smoothing": 0.75}, "above \\(gamma - 1\\) / gamma"),
        ({"dataset": "penguins"}, "either a bundled dataset or a table"),
    ],
)
def test_table_run_rejects_settings_that_do_not_fit_the_table(
    settings: dict[str, Any], match: str
) -> None:
    configuration = _configuration(**{"dataset": None, "target": "label", **settings})
    with pytest.raises(ValueError, match=match):
        run_application(configuration, _shapes())


def test_run_rejects_explaining_too_many_categories_and_a_single_class() -> None:
    table = _shapes(n=200)
    table["name"] = [f"n{index}" for index in range(len(table))]
    configuration = _configuration(
        dataset=None, target="label", features=["name"], explain_rows=None
    )
    with pytest.raises(ValueError, match="60 categories; at most 50"):
        run_application(configuration, table)
    single = _shapes().assign(label="one")
    with pytest.raises(ValueError, match="single class"):
        run_application(_configuration(dataset=None, target="label"), single)


def test_run_rejects_wrong_argument_types_and_missing_sources() -> None:
    with pytest.raises(TypeError, match="ApplicationConfiguration"):
        run_application({"dataset": "penguins"})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="DataFrame"):
        run_application(_configuration(dataset=None, target="label"), [[1]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Choose a bundled dataset or give a table"):
        run_application(_configuration(dataset=None))
    with pytest.raises(ValueError, match="Choose the target column"):
        run_application(_configuration(dataset=None), _shapes())


# ---------------------------------------------------------------------------
# the written script repeats the run
# ---------------------------------------------------------------------------


def test_script_of_a_bundled_run_draws_the_same_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configuration = _configuration(
        drop_columns=["days_since_2011"],
        cyclic_features={"mnth": 12, "weekday": 7},
        kernel="triangular",
        bandwidth_factor=1.5,
        width=9,
        height=6,
    )
    result = run_application(configuration, figure_path="figure.png")

    printed = _run_script(result.python_code, tmp_path, monkeypatch)

    assert (tmp_path / "figure.png").read_bytes() == result.image
    assert f"Test R2: {result.test_score}" in printed


def test_script_of_a_table_run_reads_the_file_and_draws_the_same_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = _shapes(seed=3).to_csv(index=False, sep=";")
    (tmp_path / "shapes.csv").write_text(text, encoding="utf-8")
    table = read_table(text, "shapes.csv")
    configuration = _configuration(
        dataset=None, target="label", max_rows=90, class_name="big", techniques=["PDP"], seed=5
    )
    result = run_application(configuration, table, table_path="shapes.csv")

    printed = _run_script(result.python_code, tmp_path, monkeypatch)

    figure = tmp_path / "fgx-shapes-label-random-forest.png"
    assert figure.read_bytes() == result.image
    assert f"Test accuracy: {result.test_score}" in printed


def test_script_of_a_mixed_classification_run_draws_class_shares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configuration = _configuration(dataset="penguins", features=["bill_length_mm", "island"])
    result = run_application(configuration, figure_path="figure.png")

    printed = _run_script(result.python_code, tmp_path, monkeypatch)

    assert '("class-dist", {"categorical_counts": False})' in result.python_code
    assert (tmp_path / "figure.png").read_bytes() == result.image
    assert f"Test accuracy: {result.test_score}" in printed


def test_script_of_a_generated_dataset_uses_the_same_random_draws_edge_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configuration = _configuration(
        dataset="synthetic_classification", seed=11, model="knn", model_parameters={}
    )
    result = run_application(configuration, figure_path="out.png")

    printed = _run_script(result.python_code, tmp_path, monkeypatch)

    assert 'load_dataset("synthetic_classification", rng=rng)' in result.python_code
    assert (tmp_path / "out.png").read_bytes() == result.image
    assert f"Test accuracy: {result.test_score}" in printed


def test_model_warnings_and_dropped_rows_become_notes() -> None:
    table = _shapes()
    table.loc[[1, 2], "size"] = np.nan

    result = run_application(
        _configuration(
            dataset=None,
            target="label",
            missing="drop",
            model="mlp",
            model_parameters={"hidden_layer_sizes": [4], "max_iter": 3},
            features=["size"],
        ),
        table,
    )

    assert result.n_rows == 118
    assert any("Removed 2 rows with missing values in 'size'" in note for note in result.warnings)
    assert any(note.startswith("ConvergenceWarning: ") for note in result.warnings)
    assert "hidden_layer_sizes=(4,)" in result.python_code


# ---------------------------------------------------------------------------
# tables with problems: column labels, empty columns, infinities, rare classes
# ---------------------------------------------------------------------------


def test_table_with_integer_column_labels_is_explained_by_their_text() -> None:
    rng = np.random.default_rng(2)
    table = pd.DataFrame(rng.normal(size=(150, 3)))
    table[3] = 2.0 * table[0] - table[2]

    result = run_application(_configuration(dataset=None, target="3", features=["0", "2"]), table)

    assert result.features == ("0", "2")
    assert result.target == "3"
    assert list(table.columns) == [0, 1, 2, 3]  # the caller's table is unchanged


def test_unknown_target_of_a_table_with_integer_labels_lists_their_text() -> None:
    table = pd.DataFrame(np.ones((20, 3)))

    with pytest.raises(ValueError, match="Unknown target '5'; the columns are '0', '1' and '2'$"):
        run_application(_configuration(dataset=None, target="5"), table)


def test_table_whose_labels_repeat_as_text_is_rejected_error() -> None:
    table = pd.DataFrame([[1.0, 2.0, 3.0]] * 20, columns=[0, "0", "y"])

    with pytest.raises(ValueError, match="several columns named '0'"):
        run_application(_configuration(dataset=None, target="y"), table)


def test_empty_columns_are_rejected_with_the_setting_that_drops_them() -> None:
    table = _shapes().assign(empty=np.nan)
    with pytest.raises(ValueError, match="Column 'empty' has no value; remove that column"):
        run_application(_configuration(dataset=None, target="label"), table)
    with pytest.raises(
        ValueError, match="Columns 'empty' and 'blank' have no value; remove those columns"
    ):
        run_application(_configuration(dataset=None, target="label"), table.assign(blank=None))

    result = run_application(
        _configuration(dataset=None, target="label", drop_columns=["empty"]), table
    )
    assert 'frame = frame.drop(columns=["empty"])' in result.python_code
    assert result.problem_type == "classification"


@pytest.mark.parametrize(
    ("missing", "note"),
    [
        ("impute", "Filled 3 missing values in 'size' and 'flag'"),
        ("drop", "Removed 3 rows with missing values in 'size' and 'flag'"),
    ],
)
def test_infinite_feature_values_count_as_missing(missing: str, note: str) -> None:
    table = _shapes().astype({"flag": float})
    table.loc[[1, 2], "size"] = [np.inf, -np.inf]
    table.loc[4, "flag"] = np.inf

    result = run_application(_configuration(dataset=None, target="label", missing=missing), table)

    assert "Treated 3 infinite values in 'size' and 'flag' as missing." in result.warnings
    assert any(warning.startswith(note) for warning in result.warnings)
    assert result.n_rows == (120 if missing == "impute" else 117)


def test_a_class_with_a_single_row_gives_an_unstratified_split_edge_case() -> None:
    table = _shapes()
    table.loc[7, "label"] = "rare"

    result = run_application(_configuration(dataset=None, target="label"), table)

    assert result.class_names[-1] == "small"
    assert any(
        "not stratified: the class 'rare' has a single row" in note for note in result.warnings
    )


# ---------------------------------------------------------------------------
# the class drawn
# ---------------------------------------------------------------------------


def test_one_class_techniques_name_the_class_they_draw() -> None:
    settings: dict[str, Any] = {"dataset": "penguins", "features": ["bill_length_mm"]}

    first = run_application(_configuration(**settings, techniques=["PDP", "PDP-class"]))
    chosen = run_application(_configuration(**settings, techniques=["l-PDP"], class_name="Gentoo"))

    assert (
        "Class drawn: 'Adelie' (the default class; choose another class to change it)."
        in first.warnings
    )
    assert "Class drawn: 'Gentoo'." in chosen.warnings


def test_a_class_without_a_one_class_technique_is_reported_as_unused() -> None:
    result = run_application(
        _configuration(dataset="penguins", features=["bill_length_mm"], class_name="Gentoo")
    )

    assert (
        "class_name 'Gentoo' is not used: class-dist, PDP-class, l-PDP-class draw every class. "
        "Add a one-class technique, such as PDP, to draw a single class."
    ) in result.warnings
    assert not any(note.startswith("Class drawn") for note in result.warnings)


def test_default_classification_and_regression_runs_add_no_class_note_edge_case() -> None:
    classification = run_application(_configuration(dataset="penguins", features=["island"]))
    regression = run_application(_configuration(features=["temp"]))

    for result in (classification, regression):
        assert not any(note.startswith(("Class drawn", "class_name")) for note in result.warnings)


# ---------------------------------------------------------------------------
# automatic feature choice
# ---------------------------------------------------------------------------


def test_automatic_choice_scores_one_copy_of_the_rows_at_a_time() -> None:
    rng = np.random.default_rng(4)
    table = pd.DataFrame(rng.normal(size=(150, 12)), columns=[f"c{i}" for i in range(12)])
    table["y"] = 3.0 * table["c4"] - 2.0 * table["c9"] + 0.5 * table["c1"]
    sizes: list[int] = []
    configuration = _configuration(
        dataset=None, target="y", model="linear", model_parameters={}, explain_rows=None
    )

    import fgx._applying.application_running as running

    original = running._prediction_matrix

    def recorded(base: Any, data: pd.DataFrame) -> np.ndarray:
        sizes.append(len(data))
        return original(base, data)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(running, "_prediction_matrix", recorded)
        result = run_application(configuration, table)

    assert result.features == ("c4", "c9", "c1")
    assert sizes == [45] * 13  # the reference, then one batch per candidate


def test_violins_alone_explain_the_categorical_features() -> None:
    configuration = _configuration(
        dataset=None, target="label", techniques=["class-violin"], features=()
    )

    result = run_application(configuration, _shapes())

    assert result.image.startswith(PNG)
    assert set(result.features) == {"color", "flag"}  # the categorical columns, not size


def test_violins_alone_on_a_bundled_dataset_skip_the_numerical_paper_features() -> None:
    result = run_application(_configuration(dataset="penguins", techniques=["class-box"]))

    assert result.image.startswith(PNG)
    assert result.features == ("island",)


def test_violins_alone_without_a_categorical_feature_raise() -> None:
    table = _shapes()[["size", "label"]]
    configuration = _configuration(dataset=None, target="label", techniques=["class-violin"])

    with pytest.raises(ValueError, match="no categorical feature"):
        run_application(configuration, table)
