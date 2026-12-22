# Installation

fgx supports Python 3.11, 3.12, 3.13 and 3.14.
It is installed from GitHub; it is not on PyPI.

```bash
python -m pip install "git+https://github.com/jparisu/fgx.git"
```

This installs the library, its dependencies
(NumPy, pandas, SciPy, scikit-learn, matplotlib and tqdm)
and the [`fgx` command](cli.md).

To install a specific release, add its tag:

```bash
python -m pip install "git+https://github.com/jparisu/fgx.git@v1.0.0"
```

Check the installation:

```bash
python -c "import fgx; print(fgx.__version__)"
```

## Optional extras

| Extra | Adds | Needed for |
|-------|------|------------|
| `plotly` | plotly, kaleido | `backend="plotly"` and static image export of plotly figures |
| `image` | Pillow 10 or later | `fgx.utilizing.trim_white_borders` and `fgx trim-borders` (command line, work in progress) |

matplotlib already installs Pillow,
so the `image` extra only makes sure that it is version 10 or later.

Extras use the `name[extra] @ url` form:

```bash
python -m pip install "fgx[plotly] @ git+https://github.com/jparisu/fgx.git"
python -m pip install "fgx[plotly,image] @ git+https://github.com/jparisu/fgx.git"
```

Without the `plotly` extra, everything else works and fgx never imports plotly.
kaleido writes PNG, SVG and PDF files of plotly figures. It drives a Chrome or
Chromium browser; if the machine has none, `plotly_get_chrome` downloads one.
HTML export needs only plotly.

## Development install

Clone the repository and install it in editable mode with the development tools
(tests, linters and the documentation builder):

```bash
git clone https://github.com/jparisu/fgx.git
cd fgx
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
pre-commit install
```

On Linux and macOS, `make install` creates `.venv` and installs fgx into it;
then activate it and run `pre-commit install`.
[Contributing](contributing.md) lists the everyday commands.
