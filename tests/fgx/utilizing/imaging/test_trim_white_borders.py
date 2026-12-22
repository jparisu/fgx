from __future__ import annotations

import sys

import numpy as np
import pytest

from fgx.utilizing.imaging import trim_white_borders

# Pillow is an optional dependency (the ``image`` extra); skip the whole module
# when it is not installed rather than failing to collect.
pytestmark = pytest.mark.image
Image = pytest.importorskip("PIL.Image")


def _white_rgb(width: int, height: int) -> np.ndarray:
    """Return an all-white ``(height, width, 3)`` uint8 array."""
    return np.full((height, width, 3), 255, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Core trimming
# ---------------------------------------------------------------------------


def test_trims_white_border_to_content() -> None:
    arr = _white_rgb(20, 16)
    arr[4:12, 6:15] = (200, 30, 30)  # rows 4..11 (8), cols 6..14 (9)
    result = trim_white_borders(Image.fromarray(arr, "RGB"))
    assert result.size == (9, 8)


def test_crop_offset_is_correct() -> None:
    arr = _white_rgb(30, 20)
    arr[5:9, 10:14] = (1, 2, 3)
    result = trim_white_borders(Image.fromarray(arr, "RGB"))
    out = np.asarray(result)
    assert result.size == (4, 4)
    assert np.all(out == np.array([1, 2, 3], dtype=np.uint8))


def test_no_white_row_or_column_remains() -> None:
    arr = _white_rgb(24, 18)
    arr[3:15, 5:20] = (0, 128, 64)
    out = np.asarray(trim_white_borders(Image.fromarray(arr, "RGB")))
    is_white = np.all(out == 255, axis=-1)
    assert not is_white.all(axis=1).any()  # no fully white row
    assert not is_white.all(axis=0).any()  # no fully white column


def test_no_border_returns_same_size() -> None:
    arr = _white_rgb(8, 8)
    arr[:, 0] = arr[:, -1] = arr[0, :] = arr[-1, :] = 0  # non-white on every edge
    img = Image.fromarray(arr, "RGB")
    assert trim_white_borders(img).size == img.size


def test_interior_white_is_preserved() -> None:
    arr = _white_rgb(20, 20)
    arr[2, 2] = 0  # top-left content
    arr[17, 17] = 0  # bottom-right content
    result = trim_white_borders(Image.fromarray(arr, "RGB"))
    out = np.asarray(result)
    assert result.size == (16, 16)  # spans rows/cols 2..17
    assert np.all(out[8, 8] == 255)  # an interior pixel stays white


def test_all_white_returns_unmodified_copy() -> None:
    img = Image.fromarray(_white_rgb(12, 9), "RGB")
    result = trim_white_borders(img)
    assert result.size == (12, 9)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def test_accepts_path_and_str_inputs(tmp_path) -> None:
    arr = _white_rgb(10, 10)
    arr[3:7, 3:7] = 0
    path = tmp_path / "in.png"
    Image.fromarray(arr, "RGB").save(path)
    assert trim_white_borders(path).size == (4, 4)
    assert trim_white_borders(str(path)).size == (4, 4)


def test_invalid_image_type_raises() -> None:
    with pytest.raises(TypeError):
        trim_white_borders(123)  # type: ignore[arg-type]


def test_exported_from_utilizing_package() -> None:
    from fgx.utilizing import trim_white_borders as exported

    assert exported is trim_white_borders


def test_missing_pillow_raises_with_the_github_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "PIL", None)  # ``from PIL import ...`` now fails
    with pytest.raises(ModuleNotFoundError) as error:
        trim_white_borders("figure.png")
    assert 'pip install "fgx[image] @ git+https://github.com/jparisu/fgx.git"' in str(error.value)


# ---------------------------------------------------------------------------
# tolerance / background
# ---------------------------------------------------------------------------


def test_tolerance_trims_near_white_border() -> None:
    arr = np.full((10, 10, 3), 250, dtype=np.uint8)  # near-white background
    arr[4:6, 4:6] = 0
    img = Image.fromarray(arr, "RGB")
    assert trim_white_borders(img).size == (10, 10)  # 250 != 255: nothing trimmed
    assert trim_white_borders(img, tolerance=5).size == (2, 2)  # within tolerance


def test_custom_background_trims_black_border() -> None:
    arr = np.zeros((10, 10, 3), dtype=np.uint8)  # black background
    arr[3:8, 3:8] = 255
    result = trim_white_borders(Image.fromarray(arr, "RGB"), background=0)
    assert result.size == (5, 5)


@pytest.mark.parametrize(
    "kwargs",
    [{"tolerance": -1}, {"tolerance": 256}, {"background": -1}, {"background": 256}],
)
def test_out_of_range_bounds_raise(kwargs: dict[str, int]) -> None:
    img = Image.fromarray(_white_rgb(4, 4), "RGB")
    with pytest.raises(ValueError):
        trim_white_borders(img, **kwargs)


# ---------------------------------------------------------------------------
# Modes: grayscale and transparency
# ---------------------------------------------------------------------------


def test_grayscale_border_trimmed_and_mode_preserved() -> None:
    arr = np.full((10, 10), 255, dtype=np.uint8)
    arr[2:8, 2:8] = 10
    result = trim_white_borders(Image.fromarray(arr, "L"))
    assert result.size == (6, 6)
    assert result.mode == "L"


def test_transparent_border_trimmed_and_alpha_preserved() -> None:
    arr = np.zeros((12, 12, 4), dtype=np.uint8)  # fully transparent
    arr[3:9, 3:9] = (10, 20, 30, 255)  # opaque content
    result = trim_white_borders(Image.fromarray(arr, "RGBA"))
    assert result.size == (6, 6)
    assert result.mode == "RGBA"
