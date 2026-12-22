"""Outcome of one application run: the figure, the model score and the script."""

from __future__ import annotations

import base64
from dataclasses import dataclass, fields
from typing import Any

from fgx._applying._shared import json_value


@dataclass(frozen=True)
class ApplicationResult:
    """The figure and the facts of a run of :func:`~fgx._applying.run_application`.

    Args:
        image: The encoded figure.
        media_type: Media type of ``image``, for example ``"image/png"``.
        format: Figure format: ``"png"``, ``"svg"``, ``"pdf"`` or ``"html"``.
        problem_type: ``"regression"`` or ``"classification"``.
        target: Target column.
        features: Explained features, in plot order.
        class_names: Classes of a classifier, as strings (empty for regression).
        model: Model preset.
        metric_name: ``"R2"`` for regression, ``"accuracy"`` for classification.
        test_score: Score on the held-out rows, or ``None`` without test rows.
        n_rows: Rows used to train and test the model.
        n_train: Training rows.
        n_test: Held-out test rows.
        credit: Credit of a bundled dataset; empty for a table.
        warnings: Notes about the run for the user (samples taken, missing
            values handled, model warnings, the class drawn, l-PDP gaps).
        elapsed_seconds: Duration of the run.
        python_code: A standalone Python script that repeats the run with the
            public fgx API.
    """

    image: bytes
    media_type: str
    format: str
    problem_type: str
    target: str
    features: tuple[str, ...]
    class_names: tuple[str, ...]
    model: str
    metric_name: str
    test_score: float | None
    n_rows: int
    n_train: int
    n_test: int
    credit: str
    warnings: tuple[str, ...]
    elapsed_seconds: float
    python_code: str

    def to_mapping(self) -> dict[str, Any]:
        """Return the result as a JSON-ready mapping.

        Returns:
            Every field, with the figure as base64 text under ``image_base64``
            instead of ``image``, and tuples as lists.
        """
        mapping: dict[str, Any] = {
            "image_base64": base64.b64encode(self.image).decode("ascii"),
        }
        for item in fields(self):
            if item.name != "image":
                mapping[item.name] = json_value(getattr(self, item.name))
        return mapping
