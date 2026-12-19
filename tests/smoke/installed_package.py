"""Smoke test of an installed fgx package (a plain script, not collected by pytest).

Install fgx from a wheel (not in editable mode), then run this script from a
directory outside the source tree, so ``import fgx`` cannot pick up the
checkout::

    python -m pip install dist/fgx-*.whl
    cd "$(mktemp -d)"
    python /path/to/fgx/tests/smoke/installed_package.py

The script checks that:

- ``fgx.__version__`` matches the installed distribution metadata;
- fgx is not imported from the ``src`` directory of the checkout, and ships
  its ``py.typed`` marker;
- both bundled CSV datasets (``bike_sharing`` and ``penguins``) load;
- a small random forest fitted through ``fgx.DatasetPipeline`` is explained by
  ``fgx.ExplanationGridPlot`` as PNG bytes, for the numerical ``temp`` feature
  of the bike-sharing data (regression) and the categorical ``island`` feature
  of the penguins data (classification).

It prints one ``OK`` line per check and exits with status 0. The first failed
check prints a ``FAIL`` line and exits with status 1. CI runs it in the
``package`` job of ``.github/workflows/ci.yml``, and the release workflow
runs it before publishing.
"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import fgx  # noqa: E402

CHECKOUT = Path(__file__).resolve().parents[2]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DATASETS = {"bike_sharing": "temp", "penguins": "island"}


def check(condition: bool, message: str) -> None:
    """Print ``OK <message>``, or exit with ``FAIL <message>`` when ``condition`` is false."""
    if not condition:
        raise SystemExit(f"FAIL {message}")
    print(f"OK {message}")


def check_installation() -> None:
    """Check the version metadata, the import location and the typing marker."""
    installed = metadata.version("fgx")
    check(
        fgx.__version__ == installed,
        f"fgx.__version__ {fgx.__version__} matches the installed metadata {installed}",
    )
    package_dir = Path(fgx.__file__).resolve().parent
    from_checkout = package_dir.is_relative_to(CHECKOUT / "src")
    check(
        not from_checkout and package_dir.parent.name != "src",
        f"fgx is installed outside a src directory: {package_dir}",
    )
    check((package_dir / "py.typed").is_file(), "fgx ships its py.typed marker")


def check_datasets() -> None:
    """Check that both bundled CSV datasets load with their expected columns."""
    for name, column in DATASETS.items():
        frame = fgx.load_dataset(name).full_dataframe()
        check(
            len(frame) > 0 and column in frame.columns,
            f"bundled dataset {name!r} loads ({len(frame)} rows, column {column!r})",
        )


def explain_png(name: str, problem_type: str, feature: str, techniques: list[str] | None) -> bytes:
    """Fit a small random forest on a bundled dataset and render one feature as PNG bytes."""
    builder = fgx.SklearnModelBuilder.from_preset(
        "random_forest", problem_type, rng=0, n_estimators=10
    )
    pipeline = fgx.DatasetPipeline(fgx.load_dataset(name), builder, test_size=0.3, rng=0).fit()
    context = fgx.ExplanationContext(fgx.ConfigurationContext(pipeline.base_configuration()))
    plot = fgx.ExplanationGridPlot(context, [feature], techniques=techniques)
    return plot.to_bytes("png")


def check_explanations() -> None:
    """Check that a regression and a classification explanation render as PNG."""
    cases = (
        ("bike_sharing", "regression", "temp", None),
        ("penguins", "classification", "island", ["PDP-class", "l-PDP-class"]),
    )
    for name, problem_type, feature, techniques in cases:
        image = explain_png(name, problem_type, feature, techniques)
        check(
            image.startswith(PNG_SIGNATURE),
            f"{problem_type} explanation of {name}.{feature} renders a PNG ({len(image)} bytes)",
        )


def main() -> None:
    """Run every check."""
    check_installation()
    check_datasets()
    check_explanations()
    print("OK installed fgx smoke test passed")


if __name__ == "__main__":
    main()
