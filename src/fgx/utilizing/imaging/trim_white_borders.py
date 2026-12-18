"""Crop the uniform white border surrounding the content of an image."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy import ndarray
    from PIL.Image import Image
else:
    ndarray = Any
    Image = Any

# Maximum value of an 8-bit colour channel; also the value of pure white.
_MAX_CHANNEL_VALUE = 255

# Guidance shown when the optional imaging dependency is not installed.
_PILLOW_MISSING_MESSAGE = (
    "trim_white_borders requires the optional 'Pillow' dependency, which is not "
    "installed. Install the imaging extra with "
    '`pip install "fgx[image] @ git+https://github.com/jparisu/fgx.git"`, or install '
    "Pillow directly with `pip install Pillow`."
)


def _has_alpha(image: Image) -> bool:
    """Return whether the image carries per-pixel transparency."""
    return image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )


def _content_bounding_box(
    pixels: ndarray, *, tolerance: int, background: int
) -> tuple[int, int, int, int] | None:
    """Return the tight ``(left, upper, right, lower)`` box around the content.

    A pixel counts as background when every channel is within ``tolerance`` of
    ``background``. Rows and columns made up entirely of background pixels along
    the borders are excluded from the box. ``None`` is returned when the whole
    image is background, i.e. when there is nothing to keep.

    Args:
        pixels: An ``(H, W, 3)`` array of 8-bit RGB values.
        tolerance: Maximum per-channel deviation from ``background`` still
            treated as background.
        background: The channel value considered blank (``255`` is white).

    Returns:
        The crop box with right and lower bounds exclusive (matching
        :meth:`PIL.Image.Image.crop`), or ``None`` if the image is all
        background.
    """
    is_background = np.all(np.abs(pixels - background) <= tolerance, axis=-1)
    has_content = ~is_background
    content_rows = np.where(np.any(has_content, axis=1))[0]
    content_cols = np.where(np.any(has_content, axis=0))[0]
    if content_rows.size == 0 or content_cols.size == 0:
        return None
    left = int(content_cols[0])
    upper = int(content_rows[0])
    right = int(content_cols[-1]) + 1
    lower = int(content_rows[-1]) + 1
    return left, upper, right, lower


def trim_white_borders(
    image: str | Path | Image,
    *,
    tolerance: int = 0,
    background: int = 255,
) -> Image:
    """Crop the uniform white margin from the borders of an image.

    Every fully-white row along the top and bottom, and every fully-white
    column along the left and right, is removed until a row or column that
    contains non-white content is reached. Interior white regions are kept, so
    the result is the tightest rectangle that still contains all the content.
    Images with an alpha channel are flattened onto ``background`` when
    detecting the margin, so transparent borders are trimmed as well; the
    returned image preserves the original mode (including transparency).

    Pillow is an optional dependency of ``fgx`` (the ``image`` extra). A
    :class:`ModuleNotFoundError` with installation guidance is raised if it is
    missing.

    Args:
        image: Path to an image file, or an already-loaded
            :class:`PIL.Image.Image`.
        tolerance: Maximum per-channel deviation from ``background`` still
            treated as blank, in ``[0, 255]``. Use a small value (for example
            ``10``) to trim near-white borders left by JPEG compression or
            anti-aliasing. Defaults to ``0`` (only exact matches).
        background: Grayscale channel value considered blank, in ``[0, 255]``.
            Defaults to ``255`` (white).

    Returns:
        A new :class:`PIL.Image.Image` cropped to its content. When the whole
        image is blank there is nothing to trim, so an unmodified copy is
        returned.

    Raises:
        ValueError: If ``tolerance`` or ``background`` is outside ``[0, 255]``.
        TypeError: If ``image`` is neither a path nor a
            :class:`PIL.Image.Image`.
        ModuleNotFoundError: If the optional Pillow dependency is not installed.
    """
    if not 0 <= background <= _MAX_CHANNEL_VALUE:
        raise ValueError(f"background must be in [0, 255], got {background}")
    if not 0 <= tolerance <= _MAX_CHANNEL_VALUE:
        raise ValueError(f"tolerance must be in [0, 255], got {tolerance}")

    try:
        from PIL import Image as pil_image
    except ModuleNotFoundError as exc:  # pragma: no cover - needs Pillow absent
        raise ModuleNotFoundError(_PILLOW_MISSING_MESSAGE) from exc

    source: Image
    if isinstance(image, (str, Path)):
        source = pil_image.open(image)
    elif isinstance(image, pil_image.Image):
        source = image
    else:
        raise TypeError(f"image must be a path or a PIL.Image.Image, got {type(image).__name__}")

    if _has_alpha(source):
        rgba = source.convert("RGBA")
        canvas = pil_image.new("RGBA", rgba.size, (background, background, background, 255))
        rgb = pil_image.alpha_composite(canvas, rgba).convert("RGB")
    else:
        rgb = source.convert("RGB")

    width, height = rgb.size
    pixels = np.frombuffer(rgb.tobytes(), dtype=np.uint8).reshape(height, width, 3).astype(np.int16)

    box = _content_bounding_box(pixels, tolerance=tolerance, background=background)
    if box is None:
        return source.copy()
    return source.crop(box)
