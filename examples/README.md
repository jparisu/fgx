# fgx examples

Small runnable examples of fgx, and the data of the interactive figures of the developer
pages. The folders mirror `src/`, so the examples of a part sit where its code does:

| File | What it is |
|------|------------|
| `fgx/<path>/<Class>__example.py` | An example of that class (or of that module of functions). |
| `fgx/<path>/<package>__example.py` | An example of the package of its folder (named like the folder). |
| `fgx/<path>/<package>__figures.py` | `FIGURE`: the data of the interactive figures of that package, computed with fgx. `PAGES`: the view each page shows; the package page usually compares its classes, a class page shows its own. |
| `build.py` | Runs every example and computes every figure. |

Each example starts with a one-line docstring: the caption the developer pages show above it.
An example that draws can save PNG images in its working folder (`plot.save("figure.png")`); the
pages show them below its output, and a package page gathers the images of its parts in a gallery. The
`__example` and `__figures` suffixes keep every file name of the repository unique: no example is
named like the code it shows.

## Run them

```bash
make examples                      # or: python examples/build.py
python examples/build.py --only coring   # only the files whose path holds "coring"; keeps the rest
python examples/fgx/mathing/dataholding/Grid__example.py   # one example
```

`build.py` runs each example in a fresh process, keeps its code and what it printed, and computes
the figures. It writes them to `devs/documentation/data/examples.js` (generated, not tracked). An
example that fails, or a figure that cannot be computed, makes it fail: the check is that they run,
never what they print. CI runs it on every pull request, and the GitHub Pages build runs it before
publishing, so the pages always show the output of the current code.

## Add one

1. Write `examples/fgx/<path>/<Class>__example.py` (or `<package>__example.py`): a docstring line, then
   plain code that prints what it shows. Keep it short and seeded.
2. For a figure, extend `FIGURE` in that folder's `<package>__figures.py` and add the page to `PAGES`. It returns plain
   numbers and text (JSON), computed with fgx; the drawing goes in
   `devs/documentation/js/figures.js`, which only draws and never computes.
3. Run `make examples`.

Abstract classes have no example of their own.
