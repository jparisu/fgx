# Contributing to fgx

Thank you for your interest in contributing to `fgx`! This document provides guidelines and instructions for contributing to this project.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally
   ```bash
   git clone https://github.com/YOUR_USERNAME/fgx.git
   cd fgx
   ```
3. Create a new branch for your contribution
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Project structure and guidelines

- `src/`: library source code
    - Python library code
    - Submodules are calling by gerunds (e.g. `utilizing/`)
    - One class per file by default
    - Every file, class and function must have a docstring with a description explaining its purpose, inputs, outputs and any important details. Use Google style docstrings.
    - Every function must be fully typed with type hints for all parameters and return values.
    - Submodules shared or helper functions live in under `shared/`
- `tests/`: library tests
    - Unittest follows same directory structure as `src/`
    - In `tests/manual` live manual tests which must be checked by a human: visualizations, user interactions, etc.
    - Every test function must contain a description of what it is testing and the expected behavior.
- `docs/`: Mkdocs public documentation
    - Public API docs are generated from docstrings in `src/`
    - User guides and other public-facing documentation are written in markdown in `docs/`
- `devs/`: designs and developers internal documentation
    - Internal design docs live in markdown files and diagrams should use plantuml
- `apps/`: applications and runnables
- `resources/`: user helpers and examples
- `pyproject.toml`: project configuration
- `.github/workflows/`: CI workflows

## Development Setup

### Prerequisites

- Python 3.12 or higher
- pip
- pre-commit

### Installation

1. Install the package in development mode with all dependencies:
   ```bash
   pip install -e ".[dev,test,docs]"
   ```

2. Install pre-commit hooks:
   ```bash
   pre-commit install
   ```

## Development Workflow

### Code Style

We use several tools to maintain code quality:

- **ruff**: For linting and formatting
- **mypy**: For type checking
- **pytest**: For testing
- **codespell**: For spell checking
- **pylint**: For code analysis

### Documentation

Update documentation when adding or changing features:

1. Add/update docstrings in code (Google style)
2. Update relevant documentation files in `docs/`
3. Build documentation locally:
   ```bash
   mkdocs serve
   ```
4. View at http://127.0.0.1:8000/

## Pull Request Checklist

- [ ] Code follows style guidelines
- [ ] Tests added/updated and passing
- [ ] Documentation updated
- [ ] CHANGELOG.md updated
- [ ] Pre-commit hooks pass
- [ ] All CI checks pass

## Code Review Process

- Maintainers will review your PR
- Address any requested changes
- Once approved, maintainers will merge your PR

## Reporting Bugs

Create an issue on GitHub with:

- Clear, descriptive title
- Steps to reproduce
- Expected vs actual behavior
- Python version and OS
- Relevant code snippets or error messages

## Suggesting Enhancements

Create an issue with:

- Clear description of the enhancement
- Use cases and benefits
- Possible implementation approach

## Code of Conduct

### Our Standards

- Be respectful and inclusive
- Welcome diverse perspectives
- Accept constructive criticism
- Focus on what's best for the community
- Show empathy towards others

### Unacceptable Behavior

- Harassment or discriminatory language
- Trolling or insulting comments
- Personal or political attacks
- Publishing others' private information
- Other conduct inappropriate in a professional setting

## Questions?

Feel free to open an issue for questions or reach out to the maintainers.

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (see [LICENSE](LICENSE) file).
