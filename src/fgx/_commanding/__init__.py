"""The ``fgx`` command line.

- ``fgx plot`` trains a model on a bundled dataset or a CSV file, explains it
  with :func:`fgx._applying.run_application` and saves the figure;
- ``fgx datasets`` lists the bundled datasets and their credits;
- ``fgx trim-borders`` crops the white margin around an image;
- ``fgx --version`` prints the version.

:func:`main` is the ``fgx`` entry point and :func:`trim_borders_main` the
``fgx-trim-borders`` one; ``python -m fgx`` runs :func:`main`.

Work in progress: this package is private and may change or go away without notice.
"""

from fgx._commanding.command_line import build_parser, main, trim_borders_main

__all__ = ["build_parser", "main", "trim_borders_main"]
