"use strict";

/* Examples: examples/, the runnable examples and the figure data of these pages. */
(function () {
  const ui = FGX.ui;
  const data = FGX.examples || { examples: {}, figures: {} };

  FGX.add({
    id: "examples",
    title: "Examples",
    kicker: "examples/",
    lead: "Runnable examples of fgx and the data of the interactive figures of these pages. They live next to the code they show and run at every build, so what the pages show is always what the current code does.",
    main:
      "<p>The folders mirror <code>src/</code>: <code>&lt;Class&gt;__example.py</code> shows a class, <code>&lt;package&gt;__example.py</code> its package, and " +
      "<code>&lt;package&gt;__figures.py</code> computes the figures of the package with fgx. <code>build.py</code> runs them all and writes the page data; " +
      "an example that fails stops the build. The check is that they run, never what they print.</p>" +
      ui.code(
        `make examples                                       # run them all and write the page data
python examples/fgx/mathing/dataholding/Grid__example.py   # run one`,
        { title: "shell" }
      ) +
      `<p>Now: ${Object.keys(data.examples).length} examples and ${Object.keys(data.figures).length} figures. ` +
      "Each one shows on the page of the part it is about, in its Example and Try it sections.</p>" +
      `<p class="source">Source: ${ui.file("examples/")}</p>`,
    sections: [
      {
        title: "Documents",
        html: () =>
          ui.links([
            { file: "examples/README.md", name: "Examples guide", note: "The layout, how to run them and how to add one." },
            { file: "examples/build.py", name: "Example runner", note: "Runs every example, computes every figure and writes the page data." },
            { file: "devs/documentation/js/figures.js", name: "Figure drawing", note: "Draws the figures from the computed data; it does no maths of its own." },
          ]),
      },
    ],
  });
})();
