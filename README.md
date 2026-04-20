# Feature Attribution Generic Explanation Framework

[![Docs](https://readthedocs.org/projects/fgx/badge/?version=latest)](https://fgx.readthedocs.io/en/latest/?badge=latest)
[![CI](https://github.com/jparisu/fgx/actions/workflows/ci.yml/badge.svg)](https://github.com/jparisu/fgx/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/jparisu/fgx/branch/main/graph/badge.svg)](https://codecov.io/gh/jparisu/fgx)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/jparisu/fgx/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)

Feature Attribution Model-Agnostic **Python library** for Machine Learning **Explainability**.

This repository implements `fgx` python library with several feature attribution agnostic-model methods for explaining predictions of machine learning models.
Mainly, it focuses on **Local-PDP** (Local Partial Dependence Plots) method, which is designed to provide reliable explanations in any dataset, removing PDP independence assumptions.

📘 **Documentation:** [https://fgx.readthedocs.io](https://fgx.readthedocs.io)

## Installation

From Git:

```bash
python -m pip install "git+https://github.com/jparisu/fgx.git"
```

From a local checkout:

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e ".[dev]"
pre-commit install
```

## Development

Useful commands:

```bash
make install
make install-current
make lint
make test
make docs
```

## License

Licensed under the Apache 2.0 License.
