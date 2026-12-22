# fgx web app

A static page that runs fgx in the browser with [Pyodide](https://pyodide.org).
Pick a bundled dataset or upload a CSV file, choose a model and the techniques,
and get the figure, the model score and the equivalent Python script.
Uploaded files are read in the browser and never sent to a server.

Live version: <https://jparisu.github.io/fgx/experiments/>

## Files

| Path | Role |
|------|------|
| `index.html` | The page. |
| `css/style.css` | Styles, light and dark. |
| `js/app.js` | Reads and updates the page. |
| `js/state.mjs` | Pure logic: defaults, form to configuration, validation, column types, figure download. |
| `js/client.mjs` | Sends requests to the worker and matches the answers. |
| `js/worker.js` | Module Web Worker: loads Pyodide, installs the fgx wheel, calls `fgx._applying.json_api`. |
| `wheels/` | The fgx wheel and `manifest.json`. Generated, not tracked. |
| `tests/` | Unit tests for `node --test`. |

The page has no build step, no framework and no npm dependencies. The only
external resource is Pyodide, loaded from jsDelivr.

## Run locally

From the repository root:

```bash
python -m pip install build
rm -f apps/experiments/wheels/*.whl
python -m build --wheel --outdir apps/experiments/wheels
python -c "import json, pathlib; w = next(pathlib.Path('apps/experiments/wheels').glob('fgx-*.whl')); pathlib.Path('apps/experiments/wheels/manifest.json').write_text(json.dumps({'wheel': w.name}) + '\n')"
python -m http.server 8000 --directory apps/experiments
```

Open <http://localhost:8000> (`make experiments` does all of this). The first load downloads Pyodide and NumPy,
pandas, SciPy, scikit-learn and Matplotlib (10-20 s); later loads come from the
browser cache.

After a change to the Python code, rebuild the wheel and the manifest, then
reload the page with the cache disabled (browser developer tools).

The page needs a server: opening `index.html` as a file does not work, because
browsers do not run module workers from `file://` URLs. If the browser console
reports a wrong MIME type for a `.mjs` file, the server does not know the
extension; serve the folder with a server that sends `text/javascript` for it.

## Test

Node 22 or newer:

```bash
node --test "apps/experiments/tests/*.test.mjs"
```

The tests cover every function of `js/state.mjs`, the worker client with a mock
worker, the worker logic with a fake Pyodide, the element ids and labels of
`index.html`, and the whole page flow (`js/app.js` on a minimal DOM in
`tests/dom.mjs`, with a mock worker). They do not load the real Pyodide.

## Deploy

`.github/workflows/pages.yml` runs on every push to `main`, on every pull request
and on demand. It runs the tests, builds the wheel, writes
`apps/experiments/wheels/manifest.json` and puts this app at `/experiments/`, next
to the landing page and the developer pages. It uploads the site as the `web-app`
artifact.

On `main`, it pushes the site to the `gh-pages` branch, which GitHub Pages serves
at <https://jparisu.github.io/fgx/>. In the repository settings, Pages must use
"Deploy from a branch" as its source, with the `gh-pages` branch and the `/ (root)` folder.

On a pull request, it publishes a preview in the `pr-preview/` folder of `gh-pages`:
the app is at `https://jparisu.github.io/fgx/pr-preview/pr-<number>/experiments/`.
A comment on the pull request links it, and closing the pull request removes it.
Pull requests from forks get no preview, only the `web-app` artifact.

## Update Pyodide

The version is the `PYODIDE_VERSION` constant at the top of `js/worker.js`, and
only there: the tests read it from there. Before you change it, check in the
[Pyodide package list](https://pyodide.org/en/stable/usage/packages-in-pyodide.html)
that the new release ships NumPy, pandas, SciPy, scikit-learn and Matplotlib.
The worker unpacks the fgx wheel into site-packages with `pyodide.unpackArchive`
and resolves no dependencies, so fgx uses the versions Pyodide ships even when
they are older than the floors in `pyproject.toml`. It does not use micropip:
micropip refuses those versions, and with `deps=False` the micropip of Pyodide
0.27 fails with "attempted to install wheel before downloading it?".
Pyodide 0.27.2 ships scikit-learn 1.6.1, and fgx asks for 1.10 only for
`categorical_encoding="native"`, which the app does not offer. tqdm is not installed: the app never imports it. If the app
starts to use a newer package feature or another dependency, add the package to
`PYODIDE_PACKAGES` or bump Pyodide.

## How the page talks to Python

The worker loads the packages, sets `MPLBACKEND=AGG`, installs the wheel named
in `wheels/manifest.json` (downloaded and unpacked into site-packages) and imports
`fgx._applying.json_api`.
Each function takes and returns JSON text and never raises:

| Function | Answer |
|----------|--------|
| `options_json()` | Datasets, model presets with their parameters, techniques per task (`one_class` marks the ones that draw a single class), kernels and default settings. |
| `profile_dataset_json(name)` | Rows, columns, a suggested type for each column of a bundled dataset, and the class names a run uses when the column is the target (`class_labels`). |
| `profile_csv_json(text, filename)` | The same for an uploaded CSV file. |
| `run_json(configuration, csv_text)` | The figure (base64), the model score, warnings, the dataset credit and the equivalent Python script. |

The page decodes an upload as UTF-8 before sending it, and rejects other
encodings with the message of `read_table`.

Answers are `{"ok": true, "result": ...}` or
`{"ok": false, "error": {"type": ..., "message": ...}}`. The page shows errors
with their message and type.
