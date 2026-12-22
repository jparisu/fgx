"""Data of the interactive figure of ``fgx._applying``: real runs of ``run_application``."""

from __future__ import annotations

import base64
import io
from typing import Any

from PIL import Image

from fgx._applying import ApplicationConfiguration, run_application

DATASETS = {"bike_sharing": ["temp", "hum"], "penguins": ["bill_length_mm", "island"]}
MODELS = ["random_forest", "knn", "linear"]


def as_data_uri(png: bytes) -> str:
    """The figure as a small PNG data URI (64 colours are enough for a plot)."""
    buffer = io.BytesIO()
    image = Image.open(io.BytesIO(png)).convert("RGB")
    image.quantize(64).save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def runs() -> dict[str, Any]:
    """One run per dataset and model: the figure, the score, the notes and the script."""
    cases: dict[str, Any] = {}
    for dataset, features in DATASETS.items():
        cases[dataset] = {}
        for model in MODELS:
            configuration = ApplicationConfiguration(
                dataset=dataset, features=features, model=model, grid_size=40, dpi=70
            )
            result = run_application(configuration)
            cases[dataset][model] = {
                "image": as_data_uri(result.image),
                "score": f"{result.metric_name} {result.test_score:.3f}",
                "rows": f"{result.n_train} rows to train, {result.n_test} to test",
                "notes": list(result.warnings),
                "code": result.python_code,
            }
    return {"datasets": list(DATASETS), "models": MODELS, "cases": cases}


FIGURE = runs
PAGES: dict[str, tuple[str, dict[str, str]]] = {
    "": ("run", {}),
    "application_running": ("run", {}),
    "ApplicationResult": ("run", {}),
}
