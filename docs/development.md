# Development

## Tooling

- Ruff for linting and formatting
- Mypy for type checking
- Pytest for testing
- MkDocs for documentation



## Commands

```bash
make install
make install-current
make format
make lint
make test
make docs
```

## Manual notebook tests

Manual validation notebooks live under `tests/manual/`.

### Run from a Python environment containing `fgx`

1. Create and activate an environment.

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install the project in editable mode and notebook dependencies.

```bash
pip install -e .
pip install jupyter ipykernel
```

3. Register the environment as a Jupyter kernel (one-time per environment name).

```bash
python -m ipykernel install --user --name fgx-dev --display-name "Python (fgx-dev)"
```

4. Start Jupyter from the repository root.

```bash
jupyter lab
```

5. Open `tests/manual/locality_visualization.ipynb` or `tests/manual/distribution_visualization.ipynb` and select the `Python (fgx-dev)` kernel.

### VS Code notebook workflow

1. Open `tests/manual/locality_visualization.ipynb` or `tests/manual/distribution_visualization.ipynb`.
2. Choose the `.venv` interpreter/kernel from the top-right kernel picker.
3. Run cells top-to-bottom and edit the configuration cell to explore different locality or distribution parameters.
