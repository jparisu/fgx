# Web app

**<https://jparisu.github.io/fgx/experiments/>**

The web app runs fgx in your browser, with nothing to install.
Pick a bundled dataset or upload a CSV file, choose the target, the features,
the model and the techniques, and press **Run**. You get:

- the figure, to view, open full size or download as PNG or SVG;
- the model's test score (R² or accuracy) and how many rows it used;
- notes about the run, such as samples taken, missing values filled or the class drawn;
- the credit of the dataset;
- a Python script that repeats the run with fgx and draws the same figure.

## Your data stays in your browser

The app runs Python in the page itself, with [Pyodide](https://pyodide.org).
An uploaded file is read by your browser and never sent anywhere: there is no
server behind the page. The only downloads are the page, the fgx package and
Pyodide with its packages, from the jsDelivr CDN.

## Using it

1. **Data.** Choose a bundled dataset, or upload a CSV file with a header row
   (comma, semicolon, tab or `|` between fields, UTF-8, up to 50 MB). A file in
   another encoding is rejected: save it as CSV UTF-8.
2. **Target and task.** The target is the column to predict. With task *auto*,
   a text target or one with at most 10 distinct whole numbers is a
   classification, anything else a regression.
3. **Columns.** One row per column: tick the features to explain, set their
   type (numerical, categorical, or cyclic with a period, such as 12 for a
   month) or drop them. The types start from a suggestion: the dataset's own
   metadata, or for a CSV file, text columns and 0/1 flags (numeric columns
   with two whole values) as categorical. With no feature ticked, the app
   explains up to three.
4. **Model.** A preset (random forest, gradient boosting, k-nearest neighbors,
   neural network or linear model) and its hyperparameters, the share of test
   rows, what to do with missing values, and the largest number of rows to train on.
5. **Explanations.** The techniques, the rows to explain and how many of them,
   the grid size, the l-PDP kernel and its bandwidth factor, the categorical
   smoothing and, for a classifier, the class to draw. Only the techniques "of
   one class" draw a single class, by default the first one; the stacked
   techniques always draw every class, so the class choice is off without a
   technique of one class.
6. **Figure.** PNG or SVG, the resolution and the size, and the seed of every
   random step.

Every option, its default and its effect is the same as in the
[command line](cli.md) (a work in progress), which lists them all. The same seed gives the same figure.

## Limits

- The first visit downloads Pyodide and NumPy, pandas, SciPy, scikit-learn and
  Matplotlib, about 30 MB, which takes 10 to 20 seconds. Later visits use the
  browser cache.
- Python in the browser is 3 to 5 times slower than on your computer. A default
  run (2000 training rows at most, 300 explained rows, 50 grid values, three
  features) takes a few seconds; more rows, a finer grid or more features take
  longer. For large data, use the [command line](cli.md) or Python.
- Uploads are limited to 50 MB. The model trains on a random sample of 2000 rows
  unless you raise *Max rows*.
- The figure is a PNG or SVG image; the interactive plotly figure is only
  available from the command line or Python.

## Run it on your computer

The page is static, so any web server can host it. From the repository root,
build the fgx wheel into `apps/experiments/wheels`, write the manifest that names it, and
serve the `apps/experiments` folder (`make experiments` does all of this):

```bash
python -m pip install build
rm -f apps/experiments/wheels/*.whl
python -m build --wheel --outdir apps/experiments/wheels
python -c "import json, pathlib; w = next(pathlib.Path('apps/experiments/wheels').glob('fgx-*.whl')); pathlib.Path('apps/experiments/wheels/manifest.json').write_text(json.dumps({'wheel': w.name}) + '\n')"
python -m http.server 8000 --directory apps/experiments
```

Then open <http://localhost:8000>. Opening `index.html` as a file does not work:
browsers only run the app's worker from a server. The page still downloads
Pyodide from jsDelivr. After changing the Python code, rebuild the wheel and the
manifest and reload the page without the cache. `apps/experiments/README.md` covers the
tests and the deployment.

## How it works

The page calls four functions of
[`fgx._applying.json_api`](api/applying.md#json-api),
part of a private package that is a work in progress. They take and return JSON:
the options, the profile of a dataset or of a CSV file, and the run itself.
The run is [`run_application`][fgx._applying.application_running.run_application],
the same function behind `fgx plot`.
