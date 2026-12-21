"use strict";

/* Documentation: docs/. */
(function () {
  const ui = FGX.ui;

  FGX.add({
    id: "docs",
    title: "Documentation",
    kicker: "docs/",
    lead: "The user documentation: how to install fgx, use it and read its figures, the method behind each technique, and the API reference. It is written for the users of the library and published on Read the Docs.",
    main:
      ui.table(
        ["Path", "What it holds"],
        [
          ["<code>index.md</code> · <code>installation.md</code> · <code>quickstart.md</code>", "the first steps"],
          ["<code>user-guide/</code>", "one guide per topic: techniques, feature types, kernels, classification, plotting, datasets, reproducibility"],
          ["<code>method.md</code> · <code>paper.md</code>", "the maths behind the techniques, and how to reproduce the paper's figures"],
          ["<code>web-app.md</code> · <code>cli.md</code>", "the web app and the command line"],
          ["<code>api/</code>", "the API reference: one page per module, filled from the docstrings by mkdocstrings"],
          ["<code>changelog.md</code> · <code>contributing.md</code> · <code>CODE_OF_CONDUCT.md</code> · <code>license.md</code>", "the root files, included as they are"],
          ["<code>images/</code>", "the figures of the pages, drawn by <code>make docs-figures</code>"],
          ["<code>scripts/</code>", "build helpers: the mkdocs hook, the docstring role links, the example checker and the figure generator"],
        ]
      ) +
      ui.code(
        `make serve-docs    # preview at http://127.0.0.1:8000
make docs          # build strictly: a warning fails
make docs-check    # run every code example of the pages
make docs-figures  # draw the figures again`,
        { title: "shell" }
      ) +
      `<p class="source">Source: ${ui.file("docs/")}</p>`,
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: "mkdocs.yml", name: "Docs settings", note: "Navigation, theme and plugins of the user docs." },
            { file: ".readthedocs.yaml", name: "Read the Docs settings", note: "Builds the docs, and a preview of the site for each pull request." },
            { file: "docs/scripts/check_snippets.py", name: "Example checker", note: "Runs every Python block of the pages and reports the failures." },
            { file: "docs/scripts/generate_figures.py", name: "Figure generator", note: "Draws the images of the pages with fixed seeds." },
          ]),
      },
    ],
  });
})();
