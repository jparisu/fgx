"""Data of the interactive figure of ``fgx.utilizing.imaging``, computed with fgx."""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image

from fgx.utilizing.imaging import trim_white_borders

TOLERANCES = [0, 6, 16, 40]


def as_data_uri(image: Image.Image) -> str:
    """The image as a PNG data URI, to show it in a page without a file."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def figure_image() -> Image.Image:
    """A figure with three rings of near-white around its content, as compression leaves."""
    pixels = np.full((120, 180, 3), 255, np.uint8)
    for margin, grey in ((8, 250), (16, 240), (24, 220)):  # lighter rings further out
        pixels[margin : 120 - margin, margin : 180 - margin] = grey
    pixels[34:86, 44:136] = (31, 98, 176)  # the content
    return Image.fromarray(pixels)


def trimmed() -> dict[str, Any]:
    """What trim_white_borders keeps of the same figure, for each tolerance."""
    image = figure_image()
    cases = {}
    for tolerance in TOLERANCES:
        result = trim_white_borders(image, tolerance=tolerance)
        cases[repr(tolerance)] = {"size": repr(result.size), "image": as_data_uri(result)}
    return {
        "original": as_data_uri(image),
        "size": repr(image.size),
        "tolerances": [repr(t) for t in TOLERANCES],
        "cases": cases,
    }


FIGURE = trimmed
PAGES = {"": ("tolerance", {}), "trim_white_borders": ("tolerance", {})}
