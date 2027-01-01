# fgx for developers

The developer documentation of fgx: how the code is built, part by part, with an interactive
graph of the whole project and the class and sequence diagrams. Every Library page is generated
from the code (docstrings, public API, imports), so it stays in step with it; hand-written pages
and content add the explanations. It works alone, and GitHub Pages publishes it at `/fgx/devs/`.

## Open it

```bash
make devdocs      # generates the data and serves these pages alone at http://127.0.0.1:8000
make diagrams     # renders the diagrams to SVG (downloads PlantUML the first time; needs Java and Graphviz)
make web          # serves the whole site: landing page, experiments and these pages
```

File links open GitHub; when the repository root is served, they open the local checkout
(`http://127.0.0.1:8000/devs/documentation/`).
Address options: `?open=all` opens every folding section, `?outside=all` shows every outside part,
`?expand=fgx/coring,fgx/mathing` expands parts of the graph.

## Layout

- `index.html`: the shell; loads the scripts in order; sets the theme before the first paint.
- `js/registry.js`: page registry (`FGX.add`, `FGX.page`) and HTML helpers (`FGX.ui`).
- `js/graph.js`: the project graph: one model (tree of parts + imports + docstrings) and its views.
- `js/widgets.js`: the other interactive figures, and the diagram viewer (no libraries).
- `js/app.js`: routing (`#/src/mathing/dataholding`), tree, search, breadcrumb, keyboard, theme, the outline of the page.
- `js/panels.js`: the side panels (tree and outline): resize by dragging their edge, hide (`t`, `o`).
- `data/imports.js`: generated from the code (not tracked); the single source of the graph and the Library pages.
- `diagrams/`: PlantUML class and sequence diagrams, in folders that mirror `src/`. Each one shows on the
  page of its folder; its SVG is generated next to it (not tracked).
- `slides/home.js`: home, the explanation flow (`#/flow`) and the intro of the Library page.
- `slides/library.js`: generates one page per module, submodule, class and function module.
- `slides/mathing.js`, `slides/dataholding.js`, …: hand-written content merged into generated pages (`FGX.page`).
- `slides/tests.js`, `examples.js`, `apps.js`, `docs.js`, `resources.js`, `devs.js`, `web.js`, `github.js`: one section per tracked folder.
- `slides/project.js`: the root files, set up and commands, code conventions.
- `js/figures.js`: draws the figures of the examples from `data/examples.js`, written by `examples/build.py` (not tracked).
- `tools/`: `build_imports.py` writes the data; `render_diagrams.py` renders the diagrams.

## Writing rules

- Describe a part by its purpose; what its sub-parts do goes on their own pages.
- Say what it does; no history, no "it does not".
- Main points visible; examples, links and details in folding sections.

## Add content to a Library page

```js
FGX.page("src/mathing/localiting", {
  lead: "One sentence: what it is for.",           // replaces the docstring as the description
  main: "<p>…</p>",                                // the Overview section, before the API section
  sections: [{ title: "Example", html: "…", mount(el) {} }],  // folding
});
```

Load the file before `slides/library.js` in `index.html`. Other pages use `FGX.add({id, title, lead, main, sections})`.
A new diagram only needs its `.puml` file in the folder of the part it shows.
