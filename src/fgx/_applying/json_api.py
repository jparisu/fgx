"""JSON entry points of the fgx web app.

The web app runs fgx in the browser with Pyodide and calls these four
functions. Each takes and returns JSON text and never raises: the answer is
``{"ok": true, "result": ...}`` on success and
``{"ok": false, "error": {"type": "<ExceptionName>", "message": "<text>"}}``
on failure.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from fgx._applying.application_options import application_options
from fgx._applying.application_running import run_application
from fgx._applying.ApplicationConfiguration import ApplicationConfiguration
from fgx._applying.table_profiling import profile_dataset, profile_table
from fgx._applying.table_reading import read_table


def options_json() -> str:
    """Return the choices of a run and the default settings.

    Returns:
        The envelope of :func:`~fgx._applying.application_options`.
    """
    return _answer(application_options)


def profile_dataset_json(name: str) -> str:
    """Return the profile of a bundled dataset.

    Args:
        name: Dataset name, for example ``"bike_sharing"``.

    Returns:
        The envelope of :func:`~fgx._applying.profile_dataset`.
    """
    return _answer(lambda: profile_dataset(name))


def profile_csv_json(text: str, filename: str = "data.csv") -> str:
    """Return the profile of an uploaded CSV file.

    Args:
        text: The file content.
        filename: The file name.

    Returns:
        The envelope of :func:`~fgx._applying.profile_table` on
        :func:`~fgx._applying.read_table` of the file; ``task`` and ``target``
        are ``null`` and ``credit`` is empty.
    """
    return _answer(lambda: profile_table(read_table(text, filename), filename))


def run_json(configuration_json: str, csv_text: str | None = None) -> str:
    """Train, explain and draw a run described by a JSON configuration.

    Args:
        configuration_json: JSON object with the settings of
            :class:`~fgx._applying.ApplicationConfiguration`; omitted keys take
            their defaults.
        csv_text: Content of an uploaded CSV file to explain instead of a
            bundled dataset. ``dataset`` must then be ``null`` or omitted, and
            ``target`` set.

    Returns:
        The envelope of :meth:`ApplicationResult.to_mapping`, whose
        ``image_base64`` holds the figure.
    """
    return _answer(lambda: _run(configuration_json, csv_text))


def _run(configuration_json: str, csv_text: str | None) -> dict[str, Any]:
    """Return the result mapping of a run."""
    mapping = json.loads(configuration_json)
    if not isinstance(mapping, dict):
        raise TypeError("the configuration must be a JSON object")
    table = None
    if csv_text is not None:
        mapping.setdefault("dataset", None)
        table = read_table(csv_text)
    configuration = ApplicationConfiguration.from_mapping(mapping)
    return run_application(configuration, table).to_mapping()


def _answer(compute: Callable[[], Any]) -> str:
    """Return the JSON envelope of ``compute()``, catching every error."""
    try:
        return json.dumps({"ok": True, "result": compute()}, allow_nan=False)
    except Exception as error:  # noqa: BLE001 - the web app needs every error as data
        message = str(error) or type(error).__name__
        envelope = {"ok": False, "error": {"type": type(error).__name__, "message": message}}
        return json.dumps(envelope)
