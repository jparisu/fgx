"""The application runner shared by the ``fgx`` command line and the web app.

One run loads a bundled dataset or a table, fits a model preset, explains it
with :class:`~fgx.explaining.ExplanationGridPlot` and returns the figure with a
Python script that repeats the run:

- :class:`ApplicationConfiguration` holds the settings and checks them;
- :func:`run_application` runs them and returns an :class:`ApplicationResult`;
- :func:`read_table` reads an uploaded CSV or TSV file and
  :func:`profile_table` / :func:`profile_dataset` describe its columns;
- :func:`application_options` lists the datasets, models, techniques and
  default settings, and :data:`KERNELS` the kernels by name;
- :mod:`fgx._applying.json_api` wraps them in JSON for the web app.

Work in progress: this package is private and may change or go away without notice.
"""

from fgx._applying._shared import KERNELS
from fgx._applying.application_options import application_options
from fgx._applying.application_running import run_application
from fgx._applying.ApplicationConfiguration import ApplicationConfiguration
from fgx._applying.ApplicationResult import ApplicationResult
from fgx._applying.table_profiling import profile_dataset, profile_table
from fgx._applying.table_reading import MAX_TABLE_BYTES, read_table

__all__ = [
    "ApplicationConfiguration",
    "ApplicationResult",
    "KERNELS",
    "MAX_TABLE_BYTES",
    "application_options",
    "profile_dataset",
    "profile_table",
    "read_table",
    "run_application",
]
