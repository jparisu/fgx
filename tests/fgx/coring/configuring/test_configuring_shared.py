from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fgx.coring.configuring._shared import column_label


def test_column_label_returns_a_string_label_unchanged() -> None:
    frame = pd.DataFrame({"age": [1.0], "income": [2.0]})

    assert column_label(frame, "income") == "income"


def test_column_label_finds_non_string_labels_by_their_name() -> None:
    frame = pd.DataFrame(np.zeros((2, 3)))

    label = column_label(frame, "2")

    assert label == 2
    assert isinstance(label, (int, np.integer))


def test_column_label_prefers_an_exact_string_match_edge_case() -> None:
    frame = pd.DataFrame([[1.0, 2.0]], columns=pd.Index([1, "1"], dtype=object))

    assert column_label(frame, "1") == "1"


def test_column_label_rejects_unknown_features() -> None:
    with pytest.raises(KeyError):
        column_label(pd.DataFrame({"a": [1.0]}), "b")
