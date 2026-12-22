"""Data of the interactive figure of ``fgx.explaining``: real figures, drawn by fgx."""

from __future__ import annotations

import base64
import io
from typing import Any

from PIL import Image

from fgx.coring import ExplanationContext
from fgx.coring.configuring import ExplanationConfiguration
from fgx.coring.configuring.basing import (
    ClassificationBaseConfiguration,
    RegressionBaseConfiguration,
)
from fgx.coring.configuring.featuring import NumericalFeatureConfiguration
from fgx.datasetting.synthetic_scenarios import (
    sample_scenario,
    toy_classification_model,
    toy_regression_model,
)
from fgx.explaining import ExplanationGridPlot

SCENARIOS = ["uniform", "correlation"]
# Each technique is a row of layers drawn in one panel, named by its layers.
REGRESSION = {
    "raw": ["raw"],
    "ICE + PDP": ["ICE", "PDP"],
    "m-ICE + m-PDP": ["m-ICE", "m-PDP"],
    "l-ICE + l-PDP": ["l-ICE", "l-PDP"],
    "l-PDP-std + l-PDP": ["l-PDP-std", "l-PDP"],
    "raw + PDP + m-PDP + l-PDP": ["raw", "PDP", "m-PDP", "l-PDP"],
}
CLASSIFICATION = {name: [name] for name in ("class-dist", "PDP-class", "l-PDP-class")}


def as_data_uri(png: bytes) -> str:
    """The figure as a small PNG data URI (64 colours are enough for a plot)."""
    buffer = io.BytesIO()
    image = Image.open(io.BytesIO(png)).convert("RGB")
    image.quantize(64).save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def techniques() -> dict[str, Any]:
    """Every technique on x1, for independent and for correlated features."""
    images: dict[str, dict[str, str]] = {}
    for scenario in SCENARIOS:
        data = sample_scenario(scenario, n=300, rng=0)
        regression = RegressionBaseConfiguration(toy_regression_model, data)
        classification = ClassificationBaseConfiguration(toy_classification_model, data)
        images[scenario] = {}
        for base, rows in ((regression, REGRESSION), (classification, CLASSIFICATION)):
            x1 = NumericalFeatureConfiguration.from_default(data, "x1")
            context = ExplanationContext(ExplanationConfiguration(base, [x1]))
            for name, row in rows.items():
                plot = ExplanationGridPlot(context, [row], width=5.0)
                images[scenario][name] = as_data_uri(plot.to_bytes())
                plot.close()
    techniques = [*REGRESSION, *CLASSIFICATION]
    return {"scenarios": SCENARIOS, "techniques": techniques, "images": images}


FIGURE = techniques
CLASSES = {
    "PointsLayer": "raw",
    "IceLayer": "l-ICE + l-PDP",
    "MeanLayer": "raw + PDP + m-PDP + l-PDP",
    "BandLayer": "l-PDP-std + l-PDP",
    "ClassStackLayer": "l-PDP-class",
    "ClassDensityLayer": "class-dist",
}
# The package pages compare two techniques; a layer page starts on its own.
PAGES = {
    "": ("compare", {}),
    "gridding": ("compare", {}),
    "gridding/ExplanationGridPlot": ("compare", {}),
    "canvasing": ("one", {"technique": "l-ICE + l-PDP"}),
    "canvasing/Canvas": ("one", {"technique": "l-ICE + l-PDP"}),
    "layering": ("compare", {}),
    **{f"layering/{name}": ("one", {"technique": key}) for name, key in CLASSES.items()},
}
