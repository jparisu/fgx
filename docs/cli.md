# Command line

!!! warning "Work in progress"
    The command line is a work in progress: its commands and options may change
    or go away without notice. It is built on the private package
    [`fgx._commanding`](api/commanding.md).

Installing fgx adds the `fgx` command. `python -m fgx` runs the same thing.

```bash
fgx plot
```

This trains a random forest on the bike-sharing data, explains it with PDP,
m-PDP and l-PDP for `temp`, `hum` and `mnth` (the paper's figure) and saves
`fgx-bike_sharing.png`. It prints what it did:

```text
Model: random_forest, regression of 'cnt', R2 = 0.861 on the 219 test rows
Rows: 728 used, 509 to train and 219 to test
Explained: temp, hum, mnth
Note: No features chosen: explaining temp, hum, mnth, the features the paper explains for this dataset.
Data credit:
  Fanaee-T, H. and Gama, J. (2013). Event labeling combining ensemble detectors ...
  License: CC-BY-4.0 (UCI original) (https://creativecommons.org/licenses/by/4.0/)
Saved fgx-bike_sharing.png (1.5 s)
```

The command line runs exactly what the [web app](web-app.md) runs, with the same
options and defaults.

## More examples

```bash
# The penguins, as an SVG file
fgx plot --dataset penguins --output penguins.svg

# Pick the features, the kernel and its width
fgx plot --features temp hum --kernel epanechnikov --bandwidth-factor 1.5

# Your own data: a CSV file and its target column
fgx plot --csv houses.csv --target price --features area rooms

# Another model, with its own hyperparameters (values are read as JSON)
fgx plot --model mlp --param hidden_layer_sizes=[32,16] alpha=0.1

# One class of a classifier, drawn with the line techniques
fgx plot --dataset penguins --techniques PDP l-PDP --class-name Gentoo

# An interactive figure (needs the plotly extra)
fgx plot --dataset penguins --output penguins.html

# The Python script that repeats the run
fgx plot --dataset penguins --print-code --quiet > penguins.py
```

The script from `--print-code` uses only the public fgx API and draws the same
figure, so it is the easiest way to go from the command line to your own code.

## `fgx plot`

Every option is optional. Left out, it takes the default below.

### Data

| Option | Default | Meaning |
|--------|---------|---------|
| `--dataset NAME` | `bike_sharing` | A bundled dataset (see `fgx datasets`). |
| `--csv PATH` | | A CSV or TSV file with a header row, instead of a dataset. |
| `--target COLUMN` | the dataset's | The column to predict. Required with `--csv`. |
| `--task` | `auto` | `regression`, `classification`, or `auto`: text targets and targets with at most 10 distinct whole numbers are classes. |
| `--categorical COLUMN ...` | from the data | The numeric columns to treat as categories. |
| `--cyclic COLUMN=PERIOD ...` | from the data | Columns that wrap around, such as `mnth=12`. |
| `--drop COLUMN ...` | none | Columns to remove first, such as identifiers. |
| `--missing` | `impute` | `impute` fills missing values with the training median or most frequent value; `drop` removes those rows. Infinite values count as missing. |
| `--max-rows N` | `2000` | Train on a random sample of N rows; `all` keeps every row. |

Text columns are always categorical. Without `--categorical` and `--cyclic`,
a bundled dataset uses its own metadata (for bike sharing, `mnth` and `weekday`
are cyclic), and a CSV file treats numeric columns with at most two distinct
whole numbers, such as 0/1 flags, as categorical.
When you give `--categorical` or `--cyclic`, the list is complete:
`--categorical` with no column treats every numeric column as a number.

The CSV reader accepts commas, semicolons, tabs or `|` between fields, UTF-8
text with or without a byte order mark, and decimal commas in semicolon files.
A column with no value stops the run; the message gives the `--drop` option
that removes it.

### Model

| Option | Default | Meaning |
|--------|---------|---------|
| `--model` | `random_forest` | `random_forest`, `gradient_boosting`, `knn`, `mlp` or `linear`. |
| `--param NAME=VALUE ...` | preset values | Hyperparameters, read as JSON: `n_estimators=200`, `max_depth=null`. Text without quotes works too: `max_features=sqrt`. |
| `--scale-numeric` | `auto` | `yes` or `no` to standardize the numeric columns; `auto` follows the preset. |
| `--test-size FRACTION` | `0.3` | Share of rows held out to score the model. A classifier's split keeps the class shares when it can; when it cannot, for example with a class of a single row, a note says so. |
| `--seed N` | `0` | Seed of every random step: the samples, the split and the model. |

### Explanations

| Option | Default | Meaning |
|--------|---------|---------|
| `--features COLUMN ...` | up to 3 | Features to explain, one column each. |
| `--techniques NAME ...` | per task | Rows of the figure. Regression: `PDP m-PDP l-PDP`. Classification: `class-dist PDP-class l-PDP-class`. |
| `--explain-split` | `test` | Rows the explanations average over: `test`, `train` or `all`. |
| `--explain-rows N` | `300` | Explain a random sample of N of those rows; `all` keeps every row. |
| `--grid-size N` | `50` | Grid values per numerical feature. |
| `--kernel` | `gaussian` | l-PDP kernel: `gaussian`, `epanechnikov`, `triangular` or `uniform`. |
| `--bandwidth-factor X` | `1` | Multiplies the Silverman width of the kernel. |
| `--smoothing LAMBDA` | `0.1` | Smoothing of the categorical kernel, at most (categories - 1) / categories. |
| `--class-name CLASS` | second of two classes, else the first | Class drawn by `PDP`, `m-PDP`, `l-PDP`, `l-PDP-std`, `all` and `raw` on a classifier. The stacked techniques always draw every class. A note names the class drawn. |
| `--no-distribution` | | Leave out the distribution row. |

Without `--features`, bike sharing and penguins explain the features of the paper.
Other data explains the three features whose shuffling changes the model's
predictions most. [Techniques](user-guide/techniques.md) and
[Kernels](user-guide/kernels.md) explain the choices.

Bounded kernels give no weight beyond their width, so the l-PDP can have gaps
where no row is close. The command prints a note when that happens; a larger
`--bandwidth-factor` closes them.

### Output

| Option | Default | Meaning |
|--------|---------|---------|
| `--output PATH` | `fgx-<data>.png` | Figure file: `.png`, `.svg`, `.pdf`, or `.html` for an interactive plotly figure. |
| `--dpi N` | `110` | Resolution of a PNG file. |
| `--width INCHES`, `--height INCHES` | automatic | Figure size. |
| `--print-code` | | Print the equivalent Python script. |
| `--quiet` | | Print only errors (and the script). |

An `.html` figure needs the plotly extra:

```bash
python -m pip install "fgx[plotly] @ git+https://github.com/jparisu/fgx.git"
```

## `fgx datasets`

```bash
fgx datasets
fgx datasets --credits penguins
```

The first command lists the bundled datasets with their task, target and
license. The second prints the description and the full credit of one of them.
Show that credit when you publish a figure made from the data.

## `fgx trim-borders`

```bash
fgx trim-borders figure.png                 # writes figure_trimmed.png
fgx trim-borders figure.png --in-place
fgx trim-borders photo.jpg -o cropped.jpg --tolerance 10
```

Crops the white margin around an image, for example before putting a figure in
a paper. `--tolerance N` also trims near-white pixels, `--background N` trims
another gray level. It needs Pillow, which matplotlib already installs.

`fgx-trim-borders` is the same command under its older name.

## Exit codes

`0` means success, `1` that the command failed (the message says why, after
`error:`), and `2` that the options were invalid. `fgx --version` prints the
version.

## From Python

The command line is a thin layer over
[`run_application`][fgx._applying.application_running.run_application],
which you can call yourself; see [fgx._applying](api/applying.md), also a work in progress.
`--print-code` shows the plain fgx calls behind a run.
